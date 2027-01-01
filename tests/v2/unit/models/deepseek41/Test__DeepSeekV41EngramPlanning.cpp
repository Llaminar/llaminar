/**
 * @file Test__DeepSeekV41EngramPlanning.cpp
 * @brief The Engram table in memory plans: its priced bytes at release size, its storage policy and its rank message.
 *
 * Metadata only. A plan without the 194.56 GiB of the release table would admit a model that cannot be loaded.
 */
#include "DeepSeekV41MetadataFixture.h"
#include "utils/CPUExecutionTestGeometry.h"
#include "fixtures/planning/ImmutableRowTableAdmissionWireReplayAccess.h"
#include "loaders/ImmutableRowTable.h"
#include "planning/ImmutableRowTableDescription.h"
#include "planning/MemoryPlanner.h"
#include "planning/PhysicalMemoryCapacityExhausted.h"
#include "planning/PlanningImmutableLookupWork.h"

#include <gtest/gtest.h>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr std::size_t kGiB = std::size_t{1} << 30, kReleaseTableBytes = std::size_t{768'022'850} * 272;

/** @brief The small directory with the table of the release model. */
ModelMemoryProfile profileWithReleaseTable()
{
    auto profile = ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture());
    auto &g = *profile.deepseek_v41;
    g.engram_table_type = static_cast<std::uint32_t>(GGUFTensorType::Q8_0);
    g.engram_row_elements = 256;
    g.engram_row_bytes = 272;
    g.engram_table_rows = 768'022'850;
    return profile;
}

DevicePlanConfig participant(std::size_t freeBytes, ImmutableRowTablePolicy policy)
{
    DevicePlanConfig c;
    c.world_rank = 0;
    c.device = DeviceId::cpu();
    c.device_compute_units = 8;
    c.cpu_execution = kSyntheticCPUExecutionGeometry;
    c.device_total_bytes = 512 * kGiB;
    c.device_free_bytes = freeBytes;
    c.max_seq_len = 256;
    c.activation_seq_len = 32;
    c.first_layer = 0;
    c.last_layer = 9;
    c.ngram_execution_policy = policy;
    declareRecordedNgramHostServices(c);
    return c;
}

ImmutableRowTableAdmissionRequest request(const ModelMemoryProfile &profile, const DevicePlanConfig &config)
{
    const std::vector<std::vector<DevicePlanConfig>> groups{{config}};
    auto result = MemoryPlanner::immutableRowTableAdmissionRequest(profile, *config.ngram_execution_policy, groups, {}, ImmutableRowTableHostPlacement::taskPolicy());
    if (!result) throw std::logic_error("the plan has no Engram consumer");
    return std::move(*result);
}

std::size_t tableBytes(const PhysicalMemoryPlan &plan) { return plan.find({0, DeviceId::cpu()})->bytes(PhysicalMemoryOwner::ImmutableTableStorage); }
ImmutableRowTablePolicy ram() { return {.storage = ImmutableRowStoragePreference::RAM}; }
} // namespace

TEST(DeepSeekV41EngramPlanning, DescriptionNamesTheRowsAndBothReaders)
{
    const auto table = immutableRowTableDescription(profileWithReleaseTable());
    ASSERT_TRUE(table);
    EXPECT_EQ(table->native_bytes, kReleaseTableBytes);
    EXPECT_EQ(table->extent().nativeBytes(), kReleaseTableBytes);
    EXPECT_EQ(table->reader_layers, (std::vector<std::uint32_t>{0, 2}));
    EXPECT_EQ(table->readersIn(0, 9), 2u);
    EXPECT_EQ(table->readersIn(1, 1), 0u);
    auto broken = *table;
    ++broken.native_bytes;
    EXPECT_THROW((void)broken.extent(), std::invalid_argument);
    EXPECT_FALSE(immutableRowTableDescription(ModelMemoryProfile{}));
}

TEST(DeepSeekV41EngramPlanning, APlanInRAMPricesEveryByteOfTheTable)
{
    const auto profile = profileWithReleaseTable();
    const auto config = participant(500 * kGiB, ram());
    const auto base = MemoryPlanner::plan(profile, {config}).physicalPlan();
    EXPECT_EQ(tableBytes(base), 0u) << "the table is added last, exactly once";
    const auto selected = ImmutableRowTablePlacementPlanner::select(request(profile, config), base);
    EXPECT_EQ(selected.placement->storage(), ImmutableRowStorage::RAM);
    EXPECT_GE(tableBytes(selected.physical_plan), kReleaseTableBytes);
    EXPECT_LT(tableBytes(selected.physical_plan), kReleaseTableBytes + (std::size_t{1} << 20)) << "only page alignment is added";
    EXPECT_EQ(selected.physical_plan.totalBytes(), base.totalBytes() + tableBytes(selected.physical_plan));

    // A complete plan with the resolved placement charges the same bytes.
    auto resolved = config;
    resolved.ngram_table_placement = selected.placement;
    EXPECT_EQ(tableBytes(MemoryPlanner::plan(profile, {resolved}).physicalPlan()), tableBytes(selected.physical_plan));
}

TEST(DeepSeekV41EngramPlanning, AHostWithoutRoomIsRefusedInsteadOfMappingTheFile)
{
    const auto profile = profileWithReleaseTable();
    const auto small = participant(190 * kGiB, ram());
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(request(profile, small), MemoryPlanner::plan(profile, {small}).physicalPlan()),
                 PhysicalMemoryCapacityExhausted);

    const auto mapped = participant(190 * kGiB, {.storage = ImmutableRowStoragePreference::MemoryMapped});
    const auto selected = ImmutableRowTablePlacementPlanner::select(request(profile, mapped), MemoryPlanner::plan(profile, {mapped}).physicalPlan());
    EXPECT_EQ(selected.placement->storage(), ImmutableRowStorage::MemoryMapped);
    EXPECT_GE(tableBytes(selected.physical_plan), kImmutableRowDefaultWindowBytes * kImmutableRowDefaultWindowCount);
    EXPECT_LT(tableBytes(selected.physical_plan), kGiB);
}

/** @brief Beside the experts of both CPUs no node holds the table, so it lies on both, and both keep the same free memory. */
TEST(DeepSeekV41EngramPlanning, ATableTooLargeForOneNodeLiesOnSeveral)
{
    const auto profile = profileWithReleaseTable();
    const auto config = participant(160 * kGiB, ram());
    const PhysicalMemoryResource other{.world_rank = 1, .device = DeviceId::cpu(), .total_bytes = 252 * kGiB, .admission_available_bytes = 190 * kGiB};
    const auto planWith = [&](std::size_t others) {
        PhysicalMemoryPlanBuilder builder(MemoryPlanner::plan(profile, {config}).physicalPlan());
        builder.add(other, PhysicalMemoryOwner::RoutedExpertWeights, others);
        return builder.build();
    };
    auto asked = request(profile, config);
    asked.input = ImmutableRowTablePlacementInput::forConsumers(asked.input.extent(), asked.input.host(), asked.input.consumers(), ImmutableRowTableHostPlacement::onNode(0));
    asked.execution_provision = nullptr;
    asked.contributions.ram = PhysicalMemoryPlanBuilder().build();
    asked.contributions.mmap = PhysicalMemoryPlanBuilder().build();
    const auto base = planWith(40 * kGiB);
    const auto select = [&](const PhysicalMemoryPlan &plan, std::vector<ImmutableRowTablePlacementInput::HostPeer> peers) {
        return ImmutableRowTablePlacementPlanner::select(asked.requested, asked.input.withHostPeers(std::move(peers)), plan, asked.contributions);
    };
    EXPECT_THROW((void)select(base, {}), PhysicalMemoryCapacityExhausted) << "no other node was offered";
    const auto selected = select(base, {{.world_rank = 1, .node = 1}});
    ASSERT_EQ(selected.placement->hostPlacement().lentParts().size(), 1u);
    const auto lent = selected.placement->hostPlacement().lentParts().front();
    EXPECT_EQ(lent.world_rank, 1);
    EXPECT_EQ(lent.node, 1);
    EXPECT_EQ(lent.bytes % 4096, 0u);
    const auto *home = selected.physical_plan.find({0, DeviceId::cpu()}), *away = selected.physical_plan.find({1, DeviceId::cpu()});
    EXPECT_EQ(away->bytes(PhysicalMemoryOwner::ImmutableTableStorage), lent.bytes);
    EXPECT_GE(tableBytes(selected.physical_plan) + lent.bytes, kReleaseTableBytes);
    EXPECT_LT(tableBytes(selected.physical_plan) + lent.bytes, kReleaseTableBytes + (std::size_t{1} << 20));
    EXPECT_TRUE(selected.physical_plan.fits());
    EXPECT_LE(std::max(home->remainingBytes(), away->remainingBytes()) - std::min(home->remainingBytes(), away->remainingBytes()), std::size_t{1} << 20);

    EXPECT_THROW((void)select(planWith(160 * kGiB), {{.world_rank = 1, .node = 1}}), PhysicalMemoryCapacityExhausted) << "both nodes together are too small";
    EXPECT_THROW((void)select(base, {{.world_rank = 2, .node = 1}}), PhysicalMemoryCapacityExhausted) << "a rank without a plan lends nothing";
}

TEST(DeepSeekV41EngramPlanning, AdmissionMessageKeepsTheTableAndRejectsAForeignOne)
{
    const auto profile = profileWithReleaseTable();
    const auto config = participant(500 * kGiB, ram());
    const std::vector requests{request(profile, config)};
    const auto &sent = requests.front();
    const auto wire = serializeImmutableRowTableAdmissionRequests(requests);
    const auto parse = [&](const ModelMemoryProfile &receiver) {
        return ImmutableRowTableAdmissionWireReplayAccess::parse(wire, 0, &receiver, sent.native_ordering_events, sent.retained_host_services);
    };
    const auto received = parse(profile);
    ASSERT_EQ(received.size(), 1u);
    EXPECT_EQ(received.front().execution_provision->table(), sent.execution_provision->table());
    EXPECT_EQ(received.front().execution_provision->consumers(), sent.execution_provision->consumers());
    EXPECT_THROW((void)received.front().execution_provision->source(), std::invalid_argument);
    auto foreign = profile;
    foreign.deepseek_v41->engram_layers = {0, 3};
    EXPECT_THROW((void)parse(foreign), std::invalid_argument);
}

/** @brief Each of the two Engram layers reads its own rows, so a token costs twice rows_per_token. */
TEST(DeepSeekV41EngramPlanning, CostCountsBothReaderLayers)
{
    const auto profile = profileWithReleaseTable();
    auto config = participant(500 * kGiB, ram());
    config.ngram_table_placement =
        ImmutableRowTablePlacementPlanner::select(request(profile, config), MemoryPlanner::plan(profile, {config}).physicalPlan()).placement;
    const std::vector devices{config};
    const std::vector ranks{0};
    const auto work = compilePlanningImmutableLookupWork(profile, devices, ranks, 10);
    EXPECT_EQ(work.live_queries, 10u * 2u * profile.deepseek_v41->engram_rows_per_layer);
    EXPECT_FALSE(work.requires_storage_read_service);
}
