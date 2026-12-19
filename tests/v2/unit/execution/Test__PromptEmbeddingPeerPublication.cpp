/**
 * @file Test__PromptEmbeddingPeerPublication.cpp
 * @brief Fail-closed admission contract of dense TP rooted prompt-image publication.
 *
 * Every TP member plans its leg of the one rooted broadcast from the same
 * request payload and the same sealed route. These device-free tests prove
 * that all members of arbitrary positive rosters agree on root, role and the
 * exact live element count (never bank capacity), that a text request, a
 * cleared map or a full warm restore plans no collective anywhere, and that
 * every malformed or foreign payload is rejected identically on every member
 * before any work could be enqueued. The admission-side map lifecycle
 * (image -> warm shorter -> decode) is covered with the staging owner.
 */
#include "execution/PromptEmbeddingPeerPublication.h"
#include "execution/PromptEmbeddingStaging.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kWidth = 3;
constexpr std::size_t kCapacity = 64;

/** @brief Device-free producer: geometry only, never encodes here. */
class FakeTower final : public IPromptEmbeddingDeviceEncoder
{
public:
    explicit FakeTower(DeviceId device, bool reject = false) : device_(device), reject_(reject) {}
    DeviceId device() const noexcept override { return device_; }
    int width() const noexcept override { return kWidth; }
    std::size_t learnedRowCount() const noexcept override { return 2; }
    std::uint64_t producerIdentity() const noexcept override { return 0x5eedu; }
    void validate(std::span<const PromptImagePatches>) const override
    {
        if (reject_) throw std::invalid_argument("image exceeds the admitted patch grid");
    }
    void encodeIntoBank(std::span<const PromptImagePatches>, float *, std::size_t, void *) const override
    {
        ADD_FAILURE() << "planning never encodes";
    }

private:
    DeviceId device_;
    bool reject_;
};

/** @brief Device rows: 2 learned rows, then each image's slots; one span per image. */
std::shared_ptr<PromptEmbeddingRows> deviceRows(std::shared_ptr<const IPromptEmbeddingDeviceEncoder> tower,
                                                std::vector<std::size_t> slots, std::size_t prompt)
{
    auto device = std::make_shared<PromptEmbeddingDeviceRows>();
    device->encoder = std::move(tower);
    device->row_count = 2;
    device->row_hashes = {11, 12};
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = kWidth;
    rows->position_rows.assign(prompt, 0);
    int position = 1;
    for (const auto count : slots)
    {
        PromptImagePatches image;
        image.bank_row = device->row_count;
        image.perm.assign(count, 0);
        image.content_hash = 100 + device->row_count;
        const int begin = position;
        rows->position_rows[static_cast<std::size_t>(position++)] = 1; // START sentinel row
        for (std::size_t s = 0; s < count; ++s)
        {
            device->row_hashes.push_back(image.content_hash * 1000 + s);
            rows->position_rows[static_cast<std::size_t>(position++)] =
                static_cast<std::int32_t>(device->row_count + s + 1);
        }
        rows->position_rows[static_cast<std::size_t>(position++)] = 2; // END sentinel row
        rows->atomic_spans.emplace_back(begin, position);
        position += 2; // text between images
        device->row_count += count;
        device->images.push_back(std::move(image));
    }
    rows->device_rows = std::move(device);
    return rows;
}

/** @brief Opaque communicator identity; planning never calls into it. */
ILocalTPContext *opaqueContext()
{
    static int storage = 0;
    return reinterpret_cast<ILocalTPContext *>(&storage);
}

PromptEmbeddingPeerRoute route(int participant, int participants)
{
    return {.context = opaqueContext(), .participant = participant, .participants = participants, .root = 0,
            .root_device = DeviceId::cuda(0), .device = DeviceId::cuda(participant)};
}
} // namespace

/** @test Every member of 2..5-wide rosters plans one root and the exact live count. */
TEST(PromptEmbeddingPeerPublication, EveryMemberAgreesOnRootRoleAndLiveExtent)
{
    const auto tower = std::make_shared<FakeTower>(DeviceId::cuda(0));
    const auto rows = deviceRows(tower, {4, 6}, 24);
    ASSERT_TRUE(rows->valid());
    for (int participants = 2; participants <= 5; ++participants)
        for (int member = 0; member < participants; ++member)
        {
            const auto plan = planPromptEmbeddingPeerTransfer(route(member, participants), rows.get(), kWidth, kCapacity);
            ASSERT_TRUE(plan) << participants << "/" << member;
            EXPECT_EQ(plan->role, member == 0 ? PromptEmbeddingPeerRole::Producer : PromptEmbeddingPeerRole::Consumer);
            EXPECT_EQ(plan->root, 0);
            EXPECT_EQ(plan->rows, 12u);
            EXPECT_EQ(plan->elements, 12u * kWidth) << "live rows only, never the admitted capacity";
            EXPECT_EQ(plan->bytes(), 12u * kWidth * sizeof(float));
        }
}

/** @test A warm partial restore broadcasts only the compact suffix; full restore and text plan nothing. */
TEST(PromptEmbeddingPeerPublication, RestoredSuffixPublishesOnlyLiveRows)
{
    const auto tower = std::make_shared<FakeTower>(DeviceId::cuda(0));
    std::shared_ptr<const PromptEmbeddingRows> original = deviceRows(tower, {4, 6}, 24);
    const auto &spans = original->atomic_spans;
    ASSERT_EQ(spans.size(), 2u);
    // Restore through the first image: learned rows + second image only.
    const auto suffix = promptEmbeddingSuffix(original, static_cast<std::size_t>(spans[1].first));
    ASSERT_TRUE(suffix);
    for (int member = 0; member < 3; ++member)
    {
        const auto plan = planPromptEmbeddingPeerTransfer(route(member, 3), suffix.get(), kWidth, kCapacity);
        ASSERT_TRUE(plan);
        EXPECT_EQ(plan->rows, 8u);
        EXPECT_EQ(plan->elements, 8u * kWidth);
    }
    // Full warm restore (and every text request) owes no tower and no collective.
    const auto full = promptEmbeddingSuffix(original, original->position_rows.size());
    EXPECT_FALSE(full);
    for (int member = 0; member < 3; ++member)
    {
        EXPECT_FALSE(planPromptEmbeddingPeerTransfer(route(member, 3), full.get(), kWidth, kCapacity));
        EXPECT_FALSE(planPromptEmbeddingPeerTransfer(route(member, 3), nullptr, kWidth, kCapacity));
    }
}

/** @test Malformed routes and foreign or host payloads fail on every member alike. */
TEST(PromptEmbeddingPeerPublication, ForeignPayloadsAreRejectedOnEveryMember)
{
    const auto tower = std::make_shared<FakeTower>(DeviceId::cuda(0));
    const auto rows = deviceRows(tower, {4}, 12);
    const auto rejectEverywhere = [](const PromptEmbeddingRows *payload, int width, std::size_t capacity) {
        for (int member = 0; member < 3; ++member)
            EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(route(member, 3), payload, width, capacity),
                         std::invalid_argument) << member;
    };
    // A tower on a non-root member is not the original continuation producer.
    rejectEverywhere(deviceRows(std::make_shared<FakeTower>(DeviceId::cuda(1)), {4}, 12).get(), kWidth, kCapacity);
    // Host rows are never uploaded or copied between TP members.
    auto host = std::make_shared<PromptEmbeddingRows>();
    host->width = kWidth;
    host->rows.assign(3 * kWidth, 1.f);
    host->position_rows = {0, 1, 2, 3};
    rejectEverywhere(host.get(), kWidth, kCapacity);
    // Width and capacity must match the admitted bank.
    rejectEverywhere(rows.get(), kWidth + 1, kCapacity);
    rejectEverywhere(rows.get(), kWidth, 5);
    // The producer's own image validation runs on every member before enqueue.
    rejectEverywhere(deviceRows(std::make_shared<FakeTower>(DeviceId::cuda(0), true), {4}, 12).get(), kWidth, kCapacity);

    // Route identity: invalid members, root naming another device, no communicator.
    auto bad = route(1, 3);
    bad.device = DeviceId::cuda(0);
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, rows.get(), kWidth, kCapacity), std::invalid_argument);
    bad = route(0, 3);
    bad.device = DeviceId::cuda(2);
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, rows.get(), kWidth, kCapacity), std::invalid_argument);
    bad = route(3, 3);
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, nullptr, kWidth, kCapacity), std::invalid_argument);
    bad = route(0, 1);
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, nullptr, kWidth, kCapacity), std::invalid_argument);
    bad = route(1, 2);
    bad.context = nullptr;
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, nullptr, kWidth, kCapacity), std::invalid_argument);
    bad = route(1, 2);
    bad.root_device = DeviceId::cpu();
    EXPECT_THROW((void)planPromptEmbeddingPeerTransfer(bad, nullptr, kWidth, kCapacity), std::invalid_argument);
}

/**
 * @test Larger image -> warm shorter restore -> decode -> reset never leaves a
 * stale image position owed. The full restore stages only a map clear that
 * covers every published position (applied at the request's first admission;
 * decode graphs never read the map), and no member plans a collective.
 */
TEST(PromptEmbeddingPeerPublication, WarmShorterRestoreAfterLargerImageOwesOnlyTheClear)
{
    const auto tower = std::make_shared<FakeTower>(DeviceId::cuda(0));
    const PromptEmbeddingBankGeometry bank{.width = kWidth, .row_capacity = kCapacity, .map_capacity = 64};
    std::vector<std::int32_t> map(bank.map_capacity, 0);
    const auto publish = [&map](PromptEmbeddingStaging &staging) {
        std::copy(staging.mapWords().begin(), staging.mapWords().end(), map.begin());
        staging.markPublished(/*retain_rows=*/true);
    };
    std::vector<PromptEmbeddingStaging> members(3);
    std::shared_ptr<const PromptEmbeddingRows> large = deviceRows(tower, {6, 8}, 40);
    for (auto &staging : members)
    {
        ASSERT_TRUE(staging.stage(large, bank));
        publish(staging);
    }
    // Same image prefix, shorter prompt, fully restored: null suffix.
    std::shared_ptr<const PromptEmbeddingRows> shorter = deviceRows(tower, {6}, 16);
    const auto suffix = promptEmbeddingSuffix(shorter, shorter->position_rows.size());
    ASSERT_FALSE(suffix);
    for (int member = 0; member < 3; ++member)
    {
        EXPECT_FALSE(planPromptEmbeddingPeerTransfer(route(member, 3), suffix.get(), kWidth, kCapacity));
        auto &staging = members[static_cast<std::size_t>(member)];
        ASSERT_TRUE(staging.stage(suffix, bank));
        EXPECT_TRUE(staging.pending());
        EXPECT_EQ(staging.rows(), nullptr);
        EXPECT_EQ(staging.mapWords().size(), large->position_rows.size()) << "clears every published position";
        publish(staging);
    }
    EXPECT_TRUE(std::all_of(map.begin(), map.end(), [](auto v) { return v == 0; }));
    // Reset to a text request: nothing further owed on any member.
    for (auto &staging : members)
    {
        ASSERT_TRUE(staging.stage(nullptr, bank));
        EXPECT_FALSE(staging.pending());
    }
}
} // namespace llaminar2
