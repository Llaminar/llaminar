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
    /** @return The global indices of the GDN layers. */
    std::vector<int> recurrentLayers(const CPUServingRecurrentStateBank &bank)
    {
        std::vector<int> layers;
        const auto ids = bank.layoutIdentity();
        for (auto id = ids.begin() + bank.attentionLayers(); id != ids.end(); ++id) layers.push_back(static_cast<int>(*id));
        return layers;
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

/** @test An image is the complete physical state of one seat. It restores every
 * byte, inactive history included, into any seat, and nothing else changes. */
TEST(CPUServingRecurrentStateBank, SeatImageRestoresTheCompletePhysicalState)
{
    const auto config = hybridConfig();
    auto authority = makeAuthority(CPUServingRecurrentStateBank::physicalBytes(config, 2));
    CPUServingRecurrentStateBank bank(config, 2, DeviceId::cpu(), *authority);
    float next = 1.0f;
    for (const int layer : recurrentLayers(bank))
    {
        auto &state = *bank.getGDNSequenceState(layer, 0);
        for (auto &value : state.recurrence_state) value = next++;
        for (auto &value : state.conv_state) value = next++;
    }
    std::vector<float> image(bank.seatFloats());
    EXPECT_EQ(static_cast<float>(image.size()), next - 1.0f);
    ASSERT_TRUE(bank.copySeat(0, image));
    EXPECT_FALSE(bank.copySeat(2, image));
    EXPECT_FALSE(bank.loadSeat(1, std::span(image).first(image.size() - 1)));
    ASSERT_TRUE(bank.loadSeat(1, image));
    for (const int layer : recurrentLayers(bank))
    {
        EXPECT_EQ(bank.getGDNSequenceState(layer, 0)->recurrence_state, bank.getGDNSequenceState(layer, 1)->recurrence_state);
        EXPECT_EQ(bank.getGDNSequenceState(layer, 0)->conv_state, bank.getGDNSequenceState(layer, 1)->conv_state);
    }
    ASSERT_TRUE(bank.resetSeat(0));
    std::vector<float> kept(bank.seatFloats());
    ASSERT_TRUE(bank.copySeat(1, kept));
    EXPECT_EQ(kept, image);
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
