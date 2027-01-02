/**
 * @file Test__DeepSeekV41PromptImages.cpp
 * @brief DeepSeek-V4.1 images at admission: the official grids, pixels and spans, the limits, and the keys of the prefix cache.
 *
 * Golden values: scripts/deepseek41/make_image_golden.py, with the official code of the model repository.
 */
#include "models/deepseek41/DeepSeekV41PromptImages.h"
#include "execution/PromptEmbeddingRows.h"
#include "utils/Sha256.h"

#include "DeepSeekV41ImageGolden.generated.h"
#include "DeepSeekV41TestPictures.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstring>
#include <map>
#include <set>

using namespace llaminar2;
using namespace llaminar2::test::dsv41;
using deepseek41::DeepSeekV41PromptImageEncoder;

namespace
{
const nlohmann::json &golden()
{
    static const auto parsed = nlohmann::json::parse(kImageGolden);
    return parsed;
}
template <typename T> std::string sha(const std::vector<T> &values)
{
    return *sha256BytesHex({reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T)});
}

/** @brief Names rows, never computes one, and remembers how the images arrived. */
class NamingTower final : public IPromptEmbeddingDeviceEncoder
{
public:
    explicit NamingTower(std::uint64_t identity = 7) : identity_(identity) {}
    DeviceId device() const noexcept override { return DeviceId::cuda(0); }
    int width() const noexcept override { return 8; }
    std::size_t learnedRowCount() const noexcept override { return 5; }
    std::uint64_t producerIdentity() const noexcept override { return identity_; }
    void validate(std::span<const PromptImagePatches> images) const override
    {
        if (images.size() > 8) throw std::invalid_argument("too many images at once");
    }
    void encodeIntoBank(std::span<const PromptImagePatches> images, float *, std::size_t, void *) const override
    {
        validate(images);
        calls.push_back(images.size());
        for (const auto &image : images) first_rows.push_back(image.bank_row);
    }
    mutable std::vector<std::size_t> calls, first_rows;

private:
    std::uint64_t identity_;
};
DeepSeekV41PromptImageEncoder encoder(std::shared_ptr<const NamingTower> tower = std::make_shared<NamingTower>())
{
    return {std::move(tower), deepseek41::imagePreprocessConfig(), 8};
}
std::vector<std::int32_t> keysOf(const multimodal::ExpandedPrompt &prompt) { return promptEmbeddingPrefixKeyTokens(prompt.tokens, *prompt.rows); }
const nlohmann::json &pictureNamed(const std::string &name)
{
    for (const auto &p : golden()["pictures"])
        if (p["name"] == name) return p;
    throw std::invalid_argument(name);
}
std::vector<std::uint8_t> fileOf(const std::string &name)
{
    const auto &p = pictureNamed(name);
    return pngFile(picture(p["formula"], p["width"], p["height"]));
}
std::string refusal(const std::vector<std::int32_t> &tokens, const std::vector<std::vector<std::uint8_t>> &images)
{
    try { (void)encoder().expand(tokens, images); }
    catch (const std::invalid_argument &error) { return error.what(); }
    return "accepted";
}
} // namespace

/** @test Every size gets the official grid, and no grid exceeds the capacity that the tower plans for. */
TEST(DeepSeekV41PromptImages, GridsAreTheOfficialOnes)
{
    const auto config = deepseek41::imagePreprocessConfig();
    int most = 0;
    for (const auto &g : golden()["grids"])
    {
        const auto grid = deepseek41::planImageGrid(g[0], g[1], config);
        EXPECT_EQ((std::vector<int>{grid.vitH, grid.vitW, grid.llmH, grid.llmW}), (std::vector<int>{g[2], g[3], g[4], g[5]})) << g[0] << " x " << g[1];
        EXPECT_LE(grid.tokens(), 1024);
        EXPECT_LE(grid.slots(), deepseek41::maxImageSlotsPerImage(config));
        most = std::max(most, grid.vitH * grid.vitW);
    }
    EXPECT_EQ(most, deepseek41::maxPatchesPerImage(config)) << "the table holds the widest picture";
    EXPECT_EQ(most, 9189);
    EXPECT_THROW((void)deepseek41::planImageGrid(0, 5, config), std::invalid_argument);
}

/** @test Pixels, patches and row types have the official bytes. */
TEST(DeepSeekV41PromptImages, PicturesHaveTheOfficialPatches)
{
    for (const auto &p : golden()["pictures"])
    {
        SCOPED_TRACE(p["name"].get<std::string>());
        const auto source = picture(p["formula"], p["width"], p["height"]);
        ASSERT_EQ(sha(source.rgb), p["rgb_sha256"].get<std::string>()) << "the formula of the test differs from the generator";
        const auto decoded = multimodal::decodeImage(pngFile(source), 64u << 20);
        ASSERT_EQ(decoded.rgb, source.rgb);
        const auto prepared = deepseek41::prepareImage(decoded, deepseek41::imagePreprocessConfig());
        EXPECT_EQ((std::vector<int>{prepared.vit_h, prepared.vit_w}), p["vit"].get<std::vector<int>>());
        EXPECT_EQ((std::vector<int>{prepared.llm_h, prepared.llm_w}), p["llm"].get<std::vector<int>>());
        EXPECT_EQ(sha(prepared.pixels.rgb), p["fitted_sha256"].get<std::string>());
        std::vector<std::uint16_t> bf16;
        bf16.reserve(prepared.patches.size());
        for (const float value : prepared.patches)
        {
            std::uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            EXPECT_EQ(bits & 0xFFFFu, 0u);
            bf16.push_back(static_cast<std::uint16_t>(bits >> 16));
        }
        EXPECT_EQ(sha(bf16), p["patches_bf16_sha256"].get<std::string>());
        // The official types number start, image, newline, end; the shared tower's roles have a padding row between start and image.
        std::vector<std::int32_t> types;
        for (const auto role : prepared.block) types.push_back(role == 0 ? 0 : role - 1);
        EXPECT_EQ(types.size(), p["tokens"].get<std::size_t>());
        EXPECT_EQ(sha(types), p["types_sha256"].get<std::string>());
    }
}

/** @test Whole conversations expand to the official ids, and every row of a span names the bank row of its role. */
TEST(DeepSeekV41PromptImages, PromptsExpandLikeTheOfficialProgram)
{
    std::map<std::string, std::vector<std::uint8_t>> files;
    for (const auto &c : golden()["prompts"])
    {
        SCOPED_TRACE(c["name"].get<std::string>());
        std::vector<std::vector<std::uint8_t>> images;
        for (const auto &name : c["images"])
        {
            auto &file = files[name];
            if (file.empty()) file = fileOf(name);
            images.push_back(file);
        }
        const auto out = encoder().expand(c["prompt_ids"].get<std::vector<std::int32_t>>(), images);
        ASSERT_EQ(out.tokens.size(), c["length"].get<std::size_t>());
        EXPECT_EQ(sha(out.tokens), c["tokens_sha256"].get<std::string>());
        ASSERT_TRUE(out.rows && out.rows->valid());
        EXPECT_TRUE(out.rows->atomic_spans.empty()) << "a chunk may cut an image";
        std::vector<std::int32_t> types;
        std::vector<int> starts;
        std::int32_t next = 5;
        for (std::size_t p = 0; p < out.tokens.size(); ++p)
        {
            const auto row = out.rows->position_rows[p] - 1;
            EXPECT_EQ(row >= 0, out.tokens[p] == deepseek41::kImageToken) << p;
            if (row == 0) starts.push_back(static_cast<int>(p));
            types.push_back(row < 0 ? -1 : row == 0 ? 0 : row == 3 ? 2 : row == 4 ? 3 : 1);
            if (row >= 5) EXPECT_EQ(row, next++) << "aligner rows follow each other in reading order";
        }
        EXPECT_EQ(static_cast<std::size_t>(next), out.rows->rowCount());
        EXPECT_EQ(sha(types), c["types_sha256"].get<std::string>());
        EXPECT_EQ(starts, c["starts"].get<std::vector<int>>());
    }
}

/** @test Keys follow the content: equal pictures in any format share them, and every change of picture, grid or projector changes them. */
TEST(DeepSeekV41PromptImages, KeysNameThePicture)
{
    const auto base = scenePicture(560, 560);
    const std::vector<std::int32_t> prompt{1, deepseek41::kImageToken, 2};
    const auto key = [&](const multimodal::RgbImage &image, bool bmp = false, std::uint64_t projector = 7) {
        const auto out = encoder(std::make_shared<NamingTower>(projector)).expand(prompt, {bmp ? bmpFile(image) : pngFile(image)});
        return std::pair{keysOf(out), out.rows->position_rows};
    };
    const auto [own, map] = key(base);
    EXPECT_EQ(own, key(base).first);
    EXPECT_EQ(own, key(base, true).first) << "the file format is no part of the picture";
    EXPECT_EQ(own.front(), 1);
    EXPECT_EQ(own.back(), 2);

    const auto differs = [&](const std::vector<std::int32_t> &other, bool learned) {
        ASSERT_EQ(own.size(), other.size());
        for (std::size_t p = 0; p < own.size(); ++p)
            if (map[p] > 5 || (learned && map[p] > 0)) EXPECT_NE(own[p], other[p]) << p;
            else EXPECT_EQ(own[p], other[p]) << p;
    };
    for (const auto [x, y] : {std::pair{0, 0}, {279, 300}, {559, 559}})
    {
        SCOPED_TRACE(x);
        auto changed = base;
        changed.rgb[changed.offset(x, y) + 1] ^= 1;
        differs(key(changed).first, false);
    }
    differs(key(base, false, 8).first, true);

    // Five keys in a row: word 0 comes back at the fifth aligner row, so a line of them repeats four independent numbers.
    std::set<std::int32_t> words;
    for (std::size_t p = 0; p < own.size(); ++p)
        if (map[p] > 5) words.insert(own[p]);
    EXPECT_EQ(words.size(), 4u);
}

/** @test Two pictures whose spans have the same length, but another grid, differ at every aligner row and where their lines end. */
TEST(DeepSeekV41PromptImages, EqualLengthIsNoEqualPicture)
{
    // 3 lines of 7 and 2 lines of 11 both have 26 rows; the grid rule gives such pairs for real sizes, too.
    const auto config = deepseek41::imagePreprocessConfig();
    std::map<int, std::pair<deepseek41::ImageGrid, std::pair<int, int>>> seen;
    bool found = false;
    for (int w = 560; w < 1400 && !found; w += 42)
        for (int h = 560; h < 1400 && !found; h += 42)
        {
            const auto grid = deepseek41::planImageGrid(w, h, config);
            const auto [at, fresh] = seen.try_emplace(grid.tokens(), grid, std::pair{w, h});
            if (fresh || at->second.first.llmH == grid.llmH) continue;
            found = true;
            const std::vector<std::int32_t> prompt{deepseek41::kImageToken};
            const auto a = encoder().expand(prompt, {pngFile(syntheticPicture(at->second.second.first, at->second.second.second))});
            const auto b = encoder().expand(prompt, {pngFile(syntheticPicture(w, h))});
            ASSERT_EQ(a.tokens, b.tokens);
            EXPECT_NE(a.rows->position_rows, b.rows->position_rows);
            const auto ka = keysOf(a), kb = keysOf(b);
            EXPECT_EQ(ka.front(), kb.front()) << "a start row is the same for every picture";
            EXPECT_NE(ka[1], kb[1]);
        }
    EXPECT_TRUE(found);
}

/** @test More images than one tower call takes arrive in groups, at the rows that the map names. */
TEST(DeepSeekV41PromptImages, ManyImagesReachTheTowerInGroups)
{
    const auto tower = std::make_shared<NamingTower>();
    std::vector<std::int32_t> tokens(19, deepseek41::kImageToken);
    std::vector<std::vector<std::uint8_t>> images;
    for (int i = 0; i < 19; ++i) images.push_back(bmpFile(syntheticPicture(60 + i, 50)));
    const auto out = encoder(tower).expand(tokens, images);
    ASSERT_TRUE(out.rows->device_rows);
    const auto &rows = *out.rows->device_rows;
    rows.encoder->validate(rows.images);
    float bank = 0;
    rows.encoder->encodeIntoBank(rows.images, &bank, 16384, &bank);
    EXPECT_EQ(tower->calls, (std::vector<std::size_t>{8, 8, 3}));
    std::vector<std::size_t> expected;
    for (const auto &image : rows.images) expected.push_back(image.bank_row);
    EXPECT_EQ(tower->first_rows, expected);
    EXPECT_TRUE(std::ranges::is_sorted(expected));
}

/** @test Every refusal names the picture and the number. */
TEST(DeepSeekV41PromptImages, RefusalsNameThePicture)
{
    constexpr auto I = deepseek41::kImageToken;
    const auto good = bmpFile(syntheticPicture(40, 40));
    EXPECT_EQ(refusal({1, I}, {}), "the prompt names 1 images, but the request holds 0");
    EXPECT_EQ(refusal({1, I}, {good, good}), "the prompt names 1 images, but the request holds 2");
    EXPECT_TRUE(refusal({I, I}, {good, {1, 2, 3}}).starts_with("image 2 of 2: unsupported or malformed image")) << refusal({I, I}, {good, {1, 2, 3}});
    const std::string webp("RIFF\x10\0\0\0WEBPVP8L\0\0\0\0", 20);
    EXPECT_EQ(refusal({I}, {{webp.begin(), webp.end()}}), "image 1 of 1: WebP images are not supported; send PNG, JPEG, GIF or BMP");
    auto huge = bmpFile(syntheticPicture(4, 4));
    huge[18] = 0, huge[19] = 0, huge[20] = 1, huge[22] = 0, huge[23] = 0x10; // 65536 x 4096
    EXPECT_EQ(refusal({I}, {huge}), "image 1 of 1: image dimensions 65536 x 4096 exceed the admitted pixel budget of 67108864");
    auto torn = pngFile(syntheticPicture(64, 64));
    torn.resize(torn.size() / 2);
    EXPECT_TRUE(refusal({I, I}, {good, torn}).starts_with("image 2 of 2: image decoding failed"));

    // 16 of the widest pictures fit; the 17th does not. It is refused by its header, before anything is decoded.
    auto wide = bmpFile(syntheticPicture(45000, 30));
    wide.resize(64);
    const std::string over = refusal(std::vector<std::int32_t>(17, I), std::vector(17, wide));
    EXPECT_EQ(over, "image 17 of 17 needs 1021 image rows, but 16341 of the 16384 that one request may hold are taken");
    EXPECT_EQ(encoder().maxImagesPerRequest(), 98);
}
