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
 *
 * Device-produced rows (the CUDA vision tower writes the bank at admission)
 * follow the same map lifecycle; the DeviceRows tests prove that, and that a
 * malformed deferred payload is rejected before it can owe any words.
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
/** @brief Device-free producer: only geometry, no GPU work (encodeIntoBank is never called here). */
class FakeDeviceEncoder final : public IPromptEmbeddingDeviceEncoder
{
public:
    DeviceId device() const noexcept override { return DeviceId::cuda(0); }
    int width() const noexcept override { return kBank.width; }
    std::size_t learnedRowCount() const noexcept override { return 2; }
    std::uint64_t producerIdentity() const noexcept override { return 0x5eedu; }
    void validate(std::span<const PromptImagePatches>) const override {}
    void encodeIntoBank(std::span<const PromptImagePatches>, float *, std::size_t, void *) const override
    {
        ADD_FAILURE() << "staging never encodes";
    }
};

/** @brief Device rows: 2 learned rows, then one image per entry of @p slots. */
std::shared_ptr<PromptEmbeddingRows> deviceRows(std::vector<std::int32_t> positions, std::vector<std::size_t> slots)
{
    auto device = std::make_shared<PromptEmbeddingDeviceRows>();
    device->encoder = std::make_shared<FakeDeviceEncoder>();
    device->row_count = 2;
    device->row_hashes = {11, 12};
    for (const auto count : slots)
    {
        PromptImagePatches image;
        image.bank_row = device->row_count;
        image.perm.assign(count, 0);
        image.content_hash = 100 + device->row_count;
        for (std::size_t s = 0; s < count; ++s) device->row_hashes.push_back(image.content_hash * 1000 + s);
        device->row_count += count;
        device->images.push_back(std::move(image));
    }
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = kBank.width;
    rows->device_rows = std::move(device);
    rows->position_rows = std::move(positions);
    return rows;
}
} // namespace

/** @test Restored images never enter the suffix producer; new image slots stay exact. */
TEST(PromptEmbeddingStaging, RestoredPrefixStagesOnlyUncachedImageRows)
{
    auto full = deviceRows({0, 1, 3, 4, 2, 0, 1, 5, 6, 2, 0}, {2, 2});
    full->atomic_spans = {{1, 5}, {6, 10}};
    ASSERT_TRUE(full->valid());
    EXPECT_EQ(promptEmbeddingSuffix(full, 0).get(), full.get());
    EXPECT_THROW((void)promptEmbeddingSuffix(full, 3), std::invalid_argument);
    EXPECT_FALSE(promptEmbeddingSuffix(full, 10));
    EXPECT_FALSE(promptEmbeddingSuffix(full, 11));
    const auto suffix = promptEmbeddingSuffix(full, 5);
    ASSERT_TRUE(suffix && suffix->valid());
    EXPECT_EQ(suffix->atomic_spans, (std::vector<std::pair<int, int>>{{6, 10}}));
    EXPECT_EQ(suffix->position_rows, (std::vector<std::int32_t>{0, 0, 0, 0, 0, 0, 1, 3, 4, 2, 0}));
    ASSERT_EQ(suffix->device_rows->images.size(), 1u);
    EXPECT_EQ(suffix->device_rows->images.front().bank_row, 2u);
    EXPECT_EQ(suffix->device_rows->images.front().content_hash, full->device_rows->images.back().content_hash);
    EXPECT_EQ(suffix->rowContentHash(2), full->rowContentHash(4));
    EXPECT_EQ(suffix->rowContentHash(3), full->rowContentHash(5));
    EXPECT_EQ(full->device_rows->images.size(), 2u); // Original prefix key source is immutable.
    EXPECT_EQ(full->position_rows[3], 4);

    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    ASSERT_TRUE(staging.stage(full, kBank));
    publish(staging, bank);
    ASSERT_TRUE(staging.stage(suffix, kBank));
    publish(staging, bank);
    EXPECT_EQ(bank[3], 0);
    EXPECT_EQ(bank[8], 4);
    ASSERT_TRUE(staging.stage(promptEmbeddingSuffix(full, 10), kBank));
    EXPECT_EQ(staging.rows(), nullptr);
    publish(staging, bank);
    EXPECT_EQ(bank, std::vector<std::int32_t>(kBank.map_capacity, 0));
}

/** @test Host rows preserve exact values and aliases when compacted around the frontier. */
TEST(PromptEmbeddingStaging, RestoredPrefixCompactsReferencedHostRows)
{
    auto full = std::make_shared<PromptEmbeddingRows>();
    full->width = 2;
    full->rows = {1, 2, 3, 4, 5, 6};
    full->position_rows = {1, 2, 0, 3, 3, 2, 0};
    const auto suffix = promptEmbeddingSuffix(full, 3);
    ASSERT_TRUE(suffix && suffix->valid());
    EXPECT_EQ(suffix->rows, (std::vector<float>{3, 4, 5, 6}));
    EXPECT_EQ(suffix->position_rows, (std::vector<std::int32_t>{0, 0, 0, 2, 2, 1, 0}));
    EXPECT_EQ(suffix->rowContentHash(1), full->rowContentHash(2));
}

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

/**
 * @test A request whose map words reached the device but whose rows or peer
 * collective then failed is still cleared by every later request, even when
 * it named more positions than the last fully published request.
 */
TEST(PromptEmbeddingStaging, FailedAfterMapEnqueueClearsTheUnionOfNamedPositions)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    ASSERT_TRUE(staging.stage(imageRows({1, 1, 1}, 1), kBank));
    publish(staging, bank);

    // A longer request writes its map, then fails (tower or collective).
    ASSERT_TRUE(staging.stage(imageRows(std::vector<std::int32_t>(12, 1), 1), kBank));
    staging.markMapEnqueued();
    std::copy(staging.mapWords().begin(), staging.mapWords().end(), bank.begin());
    EXPECT_TRUE(staging.pending());

    // A following text request (or full warm restore) clears all twelve.
    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_EQ(staging.mapWords(), std::vector<std::int32_t>(12, 0));
    publish(staging, bank);
    EXPECT_EQ(bank, std::vector<std::int32_t>(kBank.map_capacity, 0));
    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_FALSE(staging.pending());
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
/** @test Device rows follow the same image -> text -> image map lifecycle as host rows. */
TEST(PromptEmbeddingStaging, DeviceRowsImageTextImageClearsEveryPreviouslyNamedPosition)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    const auto first = deviceRows({0, 1, 3, 4, 5, 2, 0}, {3});
    ASSERT_TRUE(first->valid());
    EXPECT_EQ(first->source(), PromptEmbeddingRowSource::Device);
    EXPECT_EQ(first->rowCount(), 5u);
    ASSERT_TRUE(staging.stage(first, kBank));
    ASSERT_NE(staging.rows(), nullptr);
    EXPECT_EQ(staging.rows()->source(), PromptEmbeddingRowSource::Device);
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 7), (std::vector<std::int32_t>{0, 1, 3, 4, 5, 2, 0}));
    // The producer's host inputs stay retained as the asynchronous source.
    EXPECT_NE(staging.rows(), nullptr);

    ASSERT_TRUE(staging.stage(nullptr, kBank));
    EXPECT_EQ(staging.mapWords(), std::vector<std::int32_t>(7, 0));
    publish(staging, bank);
    EXPECT_EQ(bank, std::vector<std::int32_t>(kBank.map_capacity, 0));

    ASSERT_TRUE(staging.stage(deviceRows({3, 1}, {1}), kBank));
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 3), (std::vector<std::int32_t>{3, 1, 0}));
}

/** @test A device request that fails before publication still leaves the published map owed. */
TEST(PromptEmbeddingStaging, DeviceRowsFailedBeforePublicationStillClearsThePublishedMap)
{
    PromptEmbeddingStaging staging;
    std::vector<std::int32_t> bank(kBank.map_capacity, 0);
    ASSERT_TRUE(staging.stage(deviceRows(std::vector<std::int32_t>(9, 3), {2, 1}), kBank));
    publish(staging, bank);
    ASSERT_TRUE(staging.stage(deviceRows({3}, {1}), kBank)); // fails before admission
    ASSERT_TRUE(staging.stage(imageRows({1, 1}, 1), kBank));  // host rows after device rows
    EXPECT_EQ(staging.mapWords(), (std::vector<std::int32_t>{1, 1, 0, 0, 0, 0, 0, 0, 0}));
    publish(staging, bank);
    EXPECT_EQ(std::vector<std::int32_t>(bank.begin(), bank.begin() + 10),
              (std::vector<std::int32_t>{1, 1, 0, 0, 0, 0, 0, 0, 0, 0}));
}

/** @test Malformed device payloads are invalid and never change the owed words. */
TEST(PromptEmbeddingStaging, MalformedDeviceRowsAreRejectedBeforeStaging)
{
    PromptEmbeddingStaging staging;
    ASSERT_TRUE(staging.stage(imageRows({1, 0, 1}, 1), kBank));
    const auto owed = staging.mapWords();

    auto both_sources = deviceRows({1}, {1});
    both_sources->rows.assign(kBank.width, 1.0f);
    auto no_encoder = deviceRows({1}, {1});
    {
        auto device = std::make_shared<PromptEmbeddingDeviceRows>(*no_encoder->device_rows);
        device->encoder.reset();
        no_encoder->device_rows = device;
    }
    auto hash_count = deviceRows({1}, {1});
    {
        auto device = std::make_shared<PromptEmbeddingDeviceRows>(*hash_count->device_rows);
        device->row_hashes.pop_back();
        hash_count->device_rows = device;
    }
    auto gap = deviceRows({1}, {1, 1});
    {
        auto device = std::make_shared<PromptEmbeddingDeviceRows>(*gap->device_rows);
        device->images.back().bank_row += 1;
        gap->device_rows = device;
    }
    auto wrong_width = deviceRows({1}, {1});
    wrong_width->width = kBank.width + 1;
    auto beyond_rows = deviceRows({7}, {2});
    for (const auto &rejected : {both_sources, no_encoder, hash_count, gap, wrong_width, beyond_rows,
                                 deviceRows({1}, {kBank.row_capacity})})
    {
        EXPECT_FALSE(staging.stage(rejected, kBank));
        EXPECT_EQ(staging.mapWords(), owed);
        EXPECT_TRUE(staging.pending());
    }
}

/** @test Content hashes: host rows hash their exact bytes, device rows report the producer's hashes. */
TEST(PromptEmbeddingStaging, RowContentHashesBindRowContent)
{
    auto host = imageRows({1, 2}, 2);
    auto changed = std::make_shared<PromptEmbeddingRows>(*host);
    changed->rows[2] = 2.0f; // first value of row 1
    EXPECT_EQ(host->rowContentHash(0), changed->rowContentHash(0));
    EXPECT_NE(host->rowContentHash(1), changed->rowContentHash(1));
    EXPECT_EQ(host->rowContentHash(0), host->rowContentHash(1)) << "equal bytes, equal hash";
    const auto device = deviceRows({1, 3}, {2});
    EXPECT_EQ(device->rowContentHash(0), 11u);
    EXPECT_EQ(device->rowContentHash(3), device->device_rows->row_hashes[3]);
}
} // namespace llaminar2
