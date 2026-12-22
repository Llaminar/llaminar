/**
 * @file Test__CPUServingRecurrentStateBank.cpp
 * @brief Lifecycle and contract tests of the pooled-serving recurrent state bank (device-free).
 *
 * The bank owns each serving seat's recurrent (GDN) state for a hybrid model
 * served on the paged KV pool. These tests prove:
 *  - the PMA claim is exactly the CPU recurrent line the planner prices
 *    (one local GDN payload per seat), taken before allocation and released
 *    with the bank;
 *  - addressing follows the hybrid ring cache contract: global layer, seat 0
 *    carries the layer kernels, attention layers have no state;
 *  - seats are independent and a reset zeroes exactly one seat;
 *  - a claim beyond the admitted line fails before any state exists.
 */
#include <gtest/gtest.h>

#include "execution/serving/CPUServingRecurrentStateBank.h"
#include "execution/prefix_cache/PagedKVArchiveStore.h"
#include <filesystem>
#include "kernels/HybridKVCacheConfig.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;

    /** @brief Small Qwen3.5-shaped layer map: three GDN layers, then one attention layer, twice. */
    HybridKVCacheConfig hybridConfig()
    {
        HybridKVCacheConfig config;
        config.layer_types = {"gdn", "gdn", "gdn", "full_attention", "gdn", "gdn", "gdn", "full_attention"};
        config.gdn_conv_kernel_size = 4;
        config.gdn_state_size = 16;
        config.gdn_inner_size = 64;
        config.gdn_group_count = 2;
        config.gdn_time_step_rank = 4;
        config.n_heads = 4;
        config.local_n_heads = 4;
        return config;
    }

    /** @brief Authority admitting exactly @p bytes for the recurrent owner line. */
    std::shared_ptr<PhysicalMemoryAuthority> makeAuthority(std::size_t bytes)
    {
        PhysicalMemoryBOMBuilder cpu({.world_rank = 0, .device = DeviceId::cpu(),
                                      .total_bytes = bytes, .admission_available_bytes = bytes});
        cpu.add(PhysicalMemoryOwner::RecurrentLiveState, bytes);
        PhysicalMemoryPlanBuilder builder;
        auto plan = builder.add(cpu.build()).build();
        auto admission = std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan));
        return std::make_shared<PhysicalMemoryAuthority>(admission, 0);
    }

    std::size_t claimed(const PhysicalMemoryAuthority &authority)
    {
        return authority.claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::RecurrentLiveState,
                                      PhysicalMemoryMaterializationKind::NewAllocation);
    }
} // namespace

/** @test The claim equals one local GDN payload per seat, is live while the bank
 * lives and is returned when it is destroyed. */
TEST(CPUServingRecurrentStateBank, ClaimsExactlyThePricedRecurrentLine)
{
    const auto config = hybridConfig();
    const int seats = 3;
    const std::size_t expected = config.gdnStateGeometry().localPayloadBytes(config.countGDNLayers()) * seats;
    ASSERT_GT(expected, 0u);
    EXPECT_EQ(CPUServingRecurrentStateBank::physicalBytes(config, seats), expected);

    auto authority = makeAuthority(expected);
    {
        CPUServingRecurrentStateBank bank(config, seats, DeviceId::cpu(), *authority);
        EXPECT_EQ(claimed(*authority), expected);
        EXPECT_EQ(bank.seats(), seats);
        EXPECT_EQ(bank.gdnLayers(), 6);
        EXPECT_EQ(bank.attentionLayers(), 2);
    }
    EXPECT_EQ(claimed(*authority), 0u);
}

/** @test A bank larger than the admitted line is refused before any state exists. */
TEST(CPUServingRecurrentStateBank, RefusesAClaimBeyondTheAdmittedLine)
{
    const auto config = hybridConfig();
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 2));
    EXPECT_ANY_THROW(CPUServingRecurrentStateBank(config, 3, DeviceId::cpu(), *authority));
    EXPECT_EQ(claimed(*authority), 0u);
}

/** @test Global-layer addressing as in the hybrid ring cache: attention layers
 * and foreign seats have no state, seat 0 is the layer template with kernels,
 * other seats carry vectors only. */
TEST(CPUServingRecurrentStateBank, AddressesStateByGlobalLayerAndSeat)
{
    const auto config = hybridConfig();
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 2));
    CPUServingRecurrentStateBank bank(config, 2, DeviceId::cpu(), *authority);
    EXPECT_EQ(bank.getGDNState(3), nullptr) << "attention layer";
    EXPECT_EQ(bank.getGDNState(8), nullptr) << "outside the participant";
    EXPECT_EQ(bank.getGDNSequenceState(0, 2), nullptr) << "seat outside the admitted range";
    EXPECT_EQ(bank.getGDNSequenceState(0, -1), nullptr);
    auto *layer = bank.getGDNState(4);
    ASSERT_NE(layer, nullptr);
    EXPECT_EQ(layer, bank.getGDNSequenceState(4, 0));
    EXPECT_NE(layer->conv_kernel, nullptr);
    EXPECT_NE(layer->rec_kernel, nullptr);
    EXPECT_EQ(layer->recurrence_layout, GDNRecurrenceStateLayout::KeyMajorValueContiguous);
    auto *seat1 = bank.getGDNSequenceState(4, 1);
    ASSERT_NE(seat1, nullptr);
    EXPECT_NE(seat1, layer);
    EXPECT_EQ(seat1->recurrence_state.size(), layer->recurrence_state.size());
    EXPECT_EQ(seat1->conv_state.size(), layer->conv_state.size());
    EXPECT_GT(layer->recurrence_state.size(), 0u);
    EXPECT_GT(layer->conv_state.size(), 0u);
}

/** @test Seats are independent: writing one seat leaves the other untouched,
 * and resetting a seat zeroes exactly that seat in every GDN layer. */
TEST(CPUServingRecurrentStateBank, ResetZeroesExactlyOneSeat)
{
    const auto config = hybridConfig();
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 2));
    CPUServingRecurrentStateBank bank(config, 2, DeviceId::cpu(), *authority);
    const std::vector<int> gdn_layers = {0, 1, 2, 4, 5, 6};
    for (int layer : gdn_layers)
        for (int seat = 0; seat < 2; ++seat)
        {
            auto *state = bank.getGDNSequenceState(layer, seat);
            ASSERT_NE(state, nullptr);
            const float value = static_cast<float>(seat + 1);
            std::fill(state->recurrence_state.begin(), state->recurrence_state.end(), value);
            std::fill(state->conv_state.begin(), state->conv_state.end(), value);
        }
    EXPECT_TRUE(bank.resetSeat(1));
    EXPECT_FALSE(bank.resetSeat(2));
    for (int layer : gdn_layers)
    {
        const auto *seat0 = bank.getGDNSequenceState(layer, 0);
        const auto *seat1 = bank.getGDNSequenceState(layer, 1);
        EXPECT_TRUE(std::all_of(seat0->recurrence_state.begin(), seat0->recurrence_state.end(),
                                [](float v) { return v == 1.0f; }));
        EXPECT_TRUE(std::all_of(seat0->conv_state.begin(), seat0->conv_state.end(),
                                [](float v) { return v == 1.0f; }));
        EXPECT_TRUE(std::all_of(seat1->recurrence_state.begin(), seat1->recurrence_state.end(),
                                [](float v) { return v == 0.0f; }));
        EXPECT_TRUE(std::all_of(seat1->conv_state.begin(), seat1->conv_state.end(),
                                [](float v) { return v == 0.0f; }));
    }
    bank.resetAll();
    EXPECT_TRUE(std::all_of(bank.getGDNState(0)->recurrence_state.begin(),
                            bank.getGDNState(0)->recurrence_state.end(), [](float v) { return v == 0.0f; }));
}

/** @test Preserve each head's original epoch phase and only its live
 * history through a real disk restart. Refuse an invalid final layer
 * before mutating the first one, including when a seat is reused. */
TEST(CPUServingRecurrentStateBank, PackedCheckpointRestoresWholeSeatOrNothing)
{
    auto config = hybridConfig();
    config.first_layer_index = 11;
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 2));
    CPUServingRecurrentStateBank bank(config, 2, DeviceId::cpu(), *authority);
    const RecurrentPrefixBoundary boundary{37, 42, UINT64_MAX - 1};
    const int layers[] = {11, 12, 13, 15, 16, 17};
    for (int layer : layers)
    {
        auto &state = *bank.getGDNSequenceState(layer, 0);
        const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
        std::fill(state.conv_state.begin(), state.conv_state.end(), -static_cast<float>(layer));
        for (int h = 0; h < layout.heads(); ++h)
        {
            auto *head = state.recurrence_state.data() + h * layout.headFloats();
            std::fill_n(head, layout.headFloats(), static_cast<float>(layer * 16 + h));
            head[0] = static_cast<float>((layer + h) % CPUGDNStateLayout::kPeriod);
        }
    }

    char dir[] = "/tmp/llaminar-gdn-XXXXXX";
    ASSERT_NE(::mkdtemp(dir), nullptr);
    struct Scratch
    {
        std::filesystem::path path;
        ~Scratch() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } scratch{dir};
    const auto route = validatePagedKVDiskRoute(
        PagedKVTierLimits{.disk_cap_bytes = 1u << 20, .disk_dir = dir}, 6);
    ASSERT_TRUE(route.valid);
    std::vector<PagedKVArchiveExtentKey> keys;
    {
        PagedKVArchiveStore store(route);
        const auto packed = bank.exportPrefix(0, boundary);
        ASSERT_EQ(packed.size(), 6u);
        for (const auto &section : packed)
        {
            const auto key = store.putCheckpoint(section, boundary.ancestry_id, UINT64_MAX);
            ASSERT_TRUE(key);
            keys.push_back(*key);
        }
        EXPECT_EQ(store.quota().count(), keys.size());
    }
    PagedKVArchiveStore restarted(route);
    ASSERT_EQ(restarted.quota().count(), keys.size());
    std::vector<PagedKVSection> loaded;
    for (const auto &key : keys)
    {
        EXPECT_FALSE(restarted.get(key)) << "a recurrent extent is not attention";
        auto section = restarted.getSection(key);
        ASSERT_TRUE(section);
        loaded.push_back(std::move(*section));
    }
    auto &target = *bank.getGDNSequenceState(11, 1);
    std::fill(target.recurrence_state.begin(), target.recurrence_state.end(), -8.0f);
    const auto before = target.recurrence_state;
    auto foreign = boundary;
    ++foreign.trust_domain;
    EXPECT_FALSE(bank.importPrefix(1, foreign, loaded));
    foreign = boundary;
    ++foreign.tokens;
    EXPECT_FALSE(bank.importPrefix(1, foreign, loaded));
    foreign = boundary;
    ++foreign.ancestry_id;
    EXPECT_FALSE(bank.importPrefix(1, foreign, loaded));
    EXPECT_FALSE(bank.importPrefix(1, boundary, std::span(loaded).first(5)));
    std::swap(loaded[4], loaded[5]);
    EXPECT_FALSE(bank.importPrefix(1, boundary, loaded));
    std::swap(loaded[4], loaded[5]);
    EXPECT_EQ(target.recurrence_state, before);

    auto bad = loaded.back().serialize();
    std::fill_n(bad.begin() + PagedKVSectionHeader::kBytes + sizeof(CPUGDNPrefixLayerHeader),
                sizeof(float), std::byte{0xff});
    EXPECT_THROW((void)PagedKVSection::parse(bad), std::invalid_argument);
    ASSERT_TRUE(bank.importPrefix(1, boundary, loaded));
    for (int layer : layers)
    {
        const auto &src = *bank.getGDNSequenceState(layer, 0);
        const auto &dst = *bank.getGDNSequenceState(layer, 1);
        const CPUGDNStateLayout layout(src.n_v_heads, src.d_k, src.d_v);
        EXPECT_EQ(src.conv_state, dst.conv_state);
        for (int h = 0; h < layout.heads(); ++h)
        {
            const auto *original = src.recurrence_state.data() + h * layout.headFloats();
            const auto *restored = dst.recurrence_state.data() + h * layout.headFloats();
            const auto live = 1 + layout.matrixFloats() +
                static_cast<int>(*original) * layout.recordFloats();
            EXPECT_EQ(std::memcmp(original, restored, live * sizeof(float)), 0);
            EXPECT_TRUE(std::all_of(restored + live, restored + layout.headFloats(),
                                    [](float v) { return v == 0.0f; }));
        }
    }
    ASSERT_TRUE(bank.resetSeat(1));
    ASSERT_TRUE(bank.importPrefix(1, boundary, loaded));
    const auto replay = bank.exportPrefix(1, boundary);
    for (std::size_t i = 0; i < loaded.size(); ++i)
        EXPECT_EQ(replay[i].serialize(), loaded[i].serialize());
    EXPECT_EQ(restarted.retireAll(), keys.size());
    EXPECT_EQ(restarted.quota().bytesAdmitted(), 0u);
}

/** @test Invalid configurations are refused before any claim. */
TEST(CPUServingRecurrentStateBank, RefusesInvalidConfiguration)
{
    auto config = hybridConfig();
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 1));
    EXPECT_THROW(CPUServingRecurrentStateBank(config, 0, DeviceId::cpu(), *authority), std::invalid_argument);
    auto dense = config;
    dense.layer_types = {"full_attention", "full_attention"};
    EXPECT_THROW(CPUServingRecurrentStateBank(dense, 1, DeviceId::cpu(), *authority), std::invalid_argument);
    auto value_major = config;
    value_major.recurrence_layout = GDNRecurrenceStateLayout::ValueMajorKeyContiguous;
    EXPECT_THROW(CPUServingRecurrentStateBank(value_major, 1, DeviceId::cpu(), *authority),
                 std::invalid_argument);
    EXPECT_EQ(claimed(*authority), 0u);
}
