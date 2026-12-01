/**
 * @file Test__PromptEmbeddingStaging.cpp
 * @brief Request-to-request lifecycle of a participant's prompt-embedding map.
 *
 * The participant bank persists across requests. Each request must clear
 * every position the previous request named before naming its own, so a text
 * request after an image request, or a shorter image after a longer one,
 * never reads a stale image row. Only manual HTTP image -> text -> image runs
 * had observed this; these tests exercise the staging owner that both CPU and
 * GPU participants use, without a model or accelerator.
 */
#include "execution/PromptEmbeddingStaging.h"

#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr PromptEmbeddingBankGeometry kBank{.width = 2, .row_capacity = 8, .map_capacity = 32};

std::shared_ptr<const PromptEmbeddingRows> imageRows(std::vector<std::int32_t> positions, std::size_t row_count)
{
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = kBank.width;
    rows->rows.assign(row_count * kBank.width, 1.0f);
    rows->position_rows = std::move(positions);
    return rows;
}

/** @brief Apply the owed words as a participant writes its persistent map. */
void publish(PromptEmbeddingStaging &staging, std::vector<std::int32_t> &bank_map)
{
    const auto &words = staging.mapWords();
    std::copy(words.begin(), words.end(), bank_map.begin());
    staging.markPublished(/*retain_rows=*/true);
}
} // namespace

/** @test Image -> text -> text -> image: every request reads only its own map. */
TEST(PromptEmbeddingStaging, ImageTextImageClearsEveryPreviouslyNamedPosition)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);

    ASSERT_TRUE(staging.stage(imageRows({0, 1, 2, 2, 3, 0}, 3), kBank));
    EXPECT_TRUE(staging.pending());
    ASSERT_NE(staging.rows(), nullptr);
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 6), (std::vector<std::int32_t>{0, 1, 2, 2, 3, 0}));

    // Text: clear the six named positions, name nothing.
    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_EQ(staging.mapWords(), std::vector<std::int32_t>(6, 0));
    EXPECT_EQ(staging.rows(), nullptr);
    EXPECT_EQ(staging.namedExtent(), 0u);
    EXPECT_TRUE(staging.pending());
    publish(staging, bank);
    EXPECT_EQ(bank, std::vector<std::int32_t>(kBank.map_capacity, 0));

    // A second text request owes nothing.
    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_TRUE(staging.mapWords().empty());
    EXPECT_FALSE(staging.pending());

    ASSERT_TRUE(staging.stage(imageRows({1, 1, 0}, 1), kBank));
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 3), (std::vector<std::int32_t>{1, 1, 0}));
}

/** @test A shorter image after a longer one clears the longer tail. */
TEST(PromptEmbeddingStaging, ShorterImageClearsTheLongerTail)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    ASSERT_TRUE(staging.stage(imageRows({1, 2, 3, 4, 5, 6, 7}, 7), kBank));
    publish(staging, bank);
    ASSERT_TRUE(staging.stage(imageRows({2, 1}, 2), kBank));
    EXPECT_EQ(staging.mapWords(), (std::vector<std::int32_t>{2, 1, 0, 0, 0, 0, 0}));
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 8), (std::vector<std::int32_t>{2, 1, 0, 0, 0, 0, 0, 0}));
}

/**
 * @test A request that fails before publication cannot hide a longer published map.
 *
 * Regression: the clearing extent followed the last staged request. A short
 * image request that failed before its request-admission H2D left the
 * previous ten-position map in the bank, and the following text request
 * cleared only two positions.
 */
TEST(PromptEmbeddingStaging, FailedRequestBeforePublicationStillClearsThePublishedMap)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    ASSERT_TRUE(staging.stage(imageRows(std::vector<std::int32_t>(10, 1), 1), kBank));
    publish(staging, bank);

    ASSERT_TRUE(staging.stage(imageRows({1, 1}, 1), kBank)); // fails before admission
    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_EQ(staging.mapWords(), std::vector<std::int32_t>(10, 0));
    publish(staging, bank);
    EXPECT_EQ(bank, std::vector<std::int32_t>(kBank.map_capacity, 0));
}

/** @test Rejected rows leave the previous request's owed words untouched. */
TEST(PromptEmbeddingStaging, RejectedRowsLeaveTheOwedMapUnchanged)
{
    PromptEmbeddingStaging staging;
    ASSERT_TRUE(staging.stage(imageRows({1, 0, 1}, 1), kBank));
    const auto owed = staging.mapWords();

    auto wrong_width = std::make_shared<PromptEmbeddingRows>(*imageRows({1}, 1));
    wrong_width->width = 1;
    wrong_width->rows.assign(1, 0.0f);
    auto malformed = std::make_shared<PromptEmbeddingRows>(*imageRows({1}, 1));
    malformed->position_rows = {9};
    for (const auto &rejected : {imageRows({1}, kBank.row_capacity + 1),
                                 imageRows(std::vector<std::int32_t>(kBank.map_capacity + 1, 0), 1),
                                 std::shared_ptr<const PromptEmbeddingRows>(wrong_width),
                                 std::shared_ptr<const PromptEmbeddingRows>(malformed)})
    {
        EXPECT_FALSE(staging.stage(rejected, kBank));
        EXPECT_EQ(staging.mapWords(), owed);
        EXPECT_TRUE(staging.pending());
        EXPECT_EQ(staging.namedExtent(), 3u);
    }
}

/** @test CPU publication releases the rows; the asynchronous GPU source keeps them. */
TEST(PromptEmbeddingStaging, PublicationRetainsRowsOnlyForAsynchronousUpload)
{
    PromptEmbeddingStaging staging;
    ASSERT_TRUE(staging.stage(imageRows({1}, 1), kBank));
    staging.markPublished(/*retain_rows=*/true);
    EXPECT_NE(staging.rows(), nullptr);
    EXPECT_FALSE(staging.pending());
    ASSERT_TRUE(staging.stage(imageRows({1}, 1), kBank));
    staging.markPublished(/*retain_rows=*/false);
    EXPECT_EQ(staging.rows(), nullptr);
    EXPECT_EQ(staging.mapWords(), (std::vector<std::int32_t>{1}));
}

/** @test Randomized request streams: after each publication the bank equals that request's map. */
TEST(PromptEmbeddingStaging, RandomRequestStreamsNeverExposeAStaleRow)
{
    std::mt19937 rng(71);
    for (int stream = 0; stream < 20; ++stream)
    {
        PromptEmbeddingStaging staging;
        std::vector<std::int32_t> bank(kBank.map_capacity, 0);
        for (int request = 0; request < 50; ++request)
        {
            std::shared_ptr<const PromptEmbeddingRows> rows;
            std::vector<std::int32_t> expected(kBank.map_capacity, 0);
            if (rng() % 3 != 0)
            {
                const std::size_t row_count = 1 + rng() % kBank.row_capacity;
                std::vector<std::int32_t> positions(rng() % (kBank.map_capacity + 1));
                for (auto &position : positions)
                    position = static_cast<std::int32_t>(rng() % (row_count + 1));
                std::copy(positions.begin(), positions.end(), expected.begin());
                rows = imageRows(std::move(positions), row_count);
            }
            ASSERT_TRUE(staging.stage(rows, kBank));
            // A request may fail before admission; the next one still clears it.
            if (rng() % 5 == 0) continue;
            publish(staging, bank);
            ASSERT_EQ(bank, expected) << "stream " << stream << " request " << request;
        }
    }
}
} // namespace llaminar2
