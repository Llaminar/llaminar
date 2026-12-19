/**
 * @file Test__MoEExpertDispatchStage.cpp
 * @brief Device-free sparse-dispatch and captured-ticket protocol regressions.
 *
 * The suite proves route validation, immutable residency leases, sparse tier
 * descriptors, and exact phase-specific histogram publication at the explicit
 * heterogeneous boundary.  Ticket tests retain padded poison rows so any
 * accidental use of physical rather than logical geometry fails loudly. The
 * actual publication-wait timer retains declared phases, including M1 verifier
 * work, and reports absent metadata without manufacturing a row-based phase.
 */

#include "execution/compute_stages/ComputeStageFactory.h"
#include "execution/compute_stages/stages/MoEExpertDispatchStage.h"
#include "execution/moe/DecodeExpertHistogram.h"
#include "../../../utils/ObservedExpertDemandFixture.h"
#include "mocks/MockComputeStage.h"
#include "utils/TestTensorFactory.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2::test
{
namespace
{
    /** Captured placement is an input, never a request to admit the latest bank. */
    TEST(Test__MoEExpertDispatchEpoch, CapturedRequestRequiresExactPublishedEpoch)
    {
        using Authority = MoEOverlayDispatchEpochAuthority;
        EXPECT_EQ(resolveMoEOverlayDispatchPlacementEpoch(Authority::CapturedRequest, 2u, 0u), 2u);
        EXPECT_EQ(resolveMoEOverlayDispatchPlacementEpoch(Authority::CapturedRequest, 2u, 2u), 2u);
        EXPECT_THROW(resolveMoEOverlayDispatchPlacementEpoch(Authority::CapturedRequest, 0u, 0u), std::logic_error);
        EXPECT_THROW(resolveMoEOverlayDispatchPlacementEpoch(Authority::CapturedRequest, 2u, 3u), std::logic_error);
    }

    /** Reused host-admitted headers must not resurrect a retired sequence. */
    TEST(Test__MoEExpertDispatchEpoch, HostAdmissionIgnoresPreviousHeaderResult)
    {
        using Authority = MoEOverlayDispatchEpochAuthority;
        EXPECT_EQ(resolveMoEOverlayDispatchPlacementEpoch(Authority::HostAdmission, 2u, 0u), 0u);
        EXPECT_EQ(resolveMoEOverlayDispatchPlacementEpoch(Authority::HostAdmission, 2u, 3u), 3u);
    }


    TEST(Test__MoEExpertDispatchLeaseLifecycle,
         MappedParentCannotStealHostLeaseTerminalOwnership)
    {
        using Owner = MoEOverlayHostDispatchLeaseOwner;
        using Terminal = MoEOverlayHostDispatchLeaseTerminal;

        EXPECT_EQ(
            moeOverlayHostDispatchLeaseTerminal(
                Owner::FinalSparseReturn,
                /*final_ordered_return=*/true),
            Terminal::Release);
        EXPECT_EQ(
            moeOverlayHostDispatchLeaseTerminal(
                Owner::FinalSparseReturn,
                /*final_ordered_return=*/false),
            Terminal::Retain);
        EXPECT_EQ(
            moeOverlayHostDispatchLeaseTerminal(
                Owner::CurrentBatchLLEP,
                /*final_ordered_return=*/true),
            Terminal::Retain);
        EXPECT_EQ(
            moeOverlayHostDispatchLeaseTerminal(
                Owner::None,
                /*final_ordered_return=*/true),
            Terminal::Retain);
    }

    /** @brief Isolate the real collector's timer policy and epoch for one fixture. */
    class ScopedPublicationWaitTiming final
    {
    public:
        /** @brief Enable collection independently of inherited test export filters. */
        ScopedPublicationWaitTiming() : previous_(debugEnv().profile.enabled)
        {
            mutableDebugEnv().profile.enabled = true;
            PerfStatsCollector::reset();
        }
        /** @brief Restore the original collection policy, including assertion exits. */
        ~ScopedPublicationWaitTiming()
        {
            mutableDebugEnv().profile.enabled = previous_;
            PerfStatsCollector::reset();
        }
        ScopedPublicationWaitTiming(const ScopedPublicationWaitTiming &) = delete;
        ScopedPublicationWaitTiming &operator=(const ScopedPublicationWaitTiming &) = delete;
    private:
        bool previous_;
    };

    /** @brief Assert the emitted real wait timer and its unchanged bounded identity. */
    void expectPublicationWaitPhase(const char *expected)
    {
        auto records = PerfStatsCollector::snapshot({"moe_overlay_endpoint"});
        std::erase_if(records, [](const auto &record) {
            return record.name != "captured_ticket_publication_wait";
        });
        ASSERT_EQ(records.size(), 1u);
        const auto &record = records.front();
        EXPECT_EQ(record.kind, PerfStatRecord::Kind::Timer);
        EXPECT_EQ(record.phase, expected);
        EXPECT_EQ(record.count, 1u);
        EXPECT_EQ(record.device, DeviceId::cpu().toString());
        EXPECT_EQ(record.tags.at("consumer"), "expert_dispatch");
        EXPECT_EQ(record.tags.at("layer"), "4");
        EXPECT_EQ(record.tags.at("ordering"), "mapped_system_release_acquire");
        EXPECT_EQ(record.tags.at("stream_synchronize"), "false");
    }

    RoutedExpertTier tier(const std::string &name, const std::string &domain, bool fallback = false)
    {
        RoutedExpertTier result;
        result.name = name;
        result.domain = domain;
        result.fallback = fallback;
        return result;
    }

    RoutedExpertLayerPlacement placement(std::vector<int> routed_expert_tier)
    {
        RoutedExpertLayerPlacement result;
        result.layer = 4;
        result.routed_expert_tier = std::move(routed_expert_tier);
        return result;
    }

    std::unique_ptr<FP32Tensor> routingTensor(const std::vector<size_t> &shape, const std::vector<float> &values)
    {
        auto tensor = TestTensorFactory::createFP32(shape);
        std::copy(values.begin(), values.end(), tensor->mutable_data());
        return tensor;
    }

    MoEExpertDispatchStage::Params paramsFor(
        const ITensor *indices,
        const ITensor *weights,
        int seq_len,
        int top_k,
        std::optional<RoutedExpertLayerPlacement> expert_placement,
        std::vector<RoutedExpertTier> routed_tiers,
        MoEExpertDispatchOutput *output)
    {
        MoEExpertDispatchStage::Params params;
        params.device_id = DeviceId::cpu();
        params.routing_indices = indices;
        params.routing_weights = weights;
        params.seq_len = seq_len;
        params.top_k = top_k;
        params.d_model = 8;
        params.placement = std::move(expert_placement);
        params.routed_tiers = std::move(routed_tiers);
        params.output = output;
        return params;
    }

    int countEntry(
        const MoEExpertDispatchOutput &output,
        int tier_index,
        int token_row,
        int route_slot,
        int expert_id,
        float route_weight)
    {
        const auto &entries = output.tiers.at(static_cast<size_t>(tier_index)).entries;
        return static_cast<int>(std::count_if(entries.begin(), entries.end(), [&](const auto &entry) {
            return entry.token_row == token_row &&
                   entry.route_slot == route_slot &&
                   entry.expert_id == expert_id &&
                   entry.route_weight == route_weight;
        }));
    }

    void expectContributionExactlyOnce(
        const MoEExpertDispatchOutput &output,
        int tier_index,
        int token_row,
        int route_slot,
        int expert_id,
        float route_weight)
    {
        EXPECT_EQ(countEntry(output, tier_index, token_row, route_slot, expert_id, route_weight), 1)
            << "token=" << token_row << " slot=" << route_slot << " expert=" << expert_id
            << " tier=" << tier_index;
    }

    bool hasInputBinding(const StageBufferContract &contract, BufferId id)
    {
        return std::any_of(contract.inputs.begin(), contract.inputs.end(),
                           [id](const BufferBinding &binding)
                           {
                               return binding.id == id && binding.access == BufferAccess::READ;
                           });
    }

    RoutedExpertDomain residencyDomain(
        std::string name,
        GlobalDeviceAddress participant,
        int world_rank,
        CollectiveBackendType backend)
    {
        RoutedExpertDomain result;
        result.name = std::move(name);
        result.scope = ExecutionDomainScope::SINGLE;
        result.backend = backend;
        result.participants = {participant};
        result.world_ranks = {world_rank};
        result.owner_rank = world_rank;
        result.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        return result;
    }

    MoERoutedExpertPlacementPlan dynamicResidencyPlan()
    {
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "gpu_hot";
        plan.shared_expert_domain = "gpu_hot";
        plan.residency_policy =
            RoutedExpertResidencyPolicy::HistogramTieredCache;
        plan.domains = {
            residencyDomain(
                "gpu_hot",
                GlobalDeviceAddress::cuda(0, 0),
                0,
                CollectiveBackendType::NCCL),
            residencyDomain(
                "cpu_cold",
                GlobalDeviceAddress::cpu(1),
                1,
                CollectiveBackendType::MPI),
        };
        auto hot = tier("hot", "gpu_hot");
        hot.priority = 0;
        hot.max_experts_per_layer = 2;
        auto cold = tier("cold", "cpu_cold", true);
        cold.priority = 1;
        plan.routed_tiers = {std::move(hot), std::move(cold)};
        return plan;
    }

    class AcceptingResidencyTransport final
        : public IMoEOverlayResidencyTransport
    {
    public:
        class Wave final : public IMoEOverlayResidencyWave
        {
        public:
            explicit Wave(AcceptingResidencyTransport *owner) : owner_(owner) {}

            MoEOverlayResidencyWaveProgress pollStage(
                std::string *) noexcept override
            {
                return MoEOverlayResidencyWaveProgress::Ready;
            }

            bool beginPrepare(std::string *) noexcept override
            {
                ++owner_->prepare_calls;
                return true;
            }

            MoEOverlayResidencyWaveProgress pollPrepare(
                std::string *) noexcept override
            {
                return MoEOverlayResidencyWaveProgress::Ready;
            }

            bool beginPublication(std::string *) noexcept override
            {
                ++owner_->publication_calls;
                return true;
            }

            MoEOverlayResidencyWaveProgress pollPublication(
                std::string *) noexcept override
            {
                return MoEOverlayResidencyWaveProgress::Ready;
            }

            void abortStaged() noexcept override {}

            void retirePrevious() noexcept override
            {
                ++owner_->retire_calls;
            }

        private:
            AcceptingResidencyTransport *owner_ = nullptr;
        };

        MoEOverlayResidencyStageStart beginStage(
            const MoEOverlayResidencyTransaction &) override
        {
            ++stage_calls;
            return {
                .status = MoEOverlayResidencyStageStartStatus::Started,
                .wave = std::make_unique<Wave>(this),
            };
        }

        int stage_calls = 0;
        int prepare_calls = 0;
        int publication_calls = 0;
        int retire_calls = 0;
    };

} // namespace

class Test__MoEExpertDispatchStage : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ctx_ = std::make_unique<llaminar2::testing::MockDeviceContext>(DeviceId::cpu(), ComputeBackendType::CPU);
    }

    std::unique_ptr<llaminar2::testing::MockDeviceContext> ctx_;
};

TEST_F(Test__MoEExpertDispatchStage, PrefillTwoTiersRoutesEveryContributionOnceAndStableTokenRows)
{
    constexpr int seq_len = 3;
    constexpr int top_k = 2;
    auto indices = routingTensor({seq_len, top_k}, {0.0f, 3.0f,
                                                    2.0f, 1.0f,
                                                    1.0f, 0.0f});
    auto weights = routingTensor({seq_len, top_k}, {0.25f, 0.75f,
                                                    0.40f, 0.60f,
                                                    0.55f, 0.45f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 1, 0, 1}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);
    MoEExpertDispatchStage stage(params);

    ASSERT_TRUE(stage.execute(ctx_.get()));

    EXPECT_EQ(stage.type(), ComputeStageType::MOE_EXPERT_DISPATCH);
    EXPECT_EQ(output.seq_len, seq_len);
    EXPECT_EQ(output.top_k, top_k);
    EXPECT_EQ(output.d_model, 8);
    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_EQ(output.tiers[0].tier_name, "hot");
    EXPECT_EQ(output.tiers[0].domain, "gpu_hot");
    EXPECT_EQ(output.tiers[1].tier_name, "cold");
    EXPECT_EQ(output.tiers[1].domain, "cpu_cold");

    EXPECT_EQ(output.tiers[0].token_rows, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(output.tiers[0].entries.size(), 3u);
    EXPECT_EQ(output.tiers[1].entries.size(), 3u);

    expectContributionExactlyOnce(output, 0, 0, 0, 0, 0.25f);
    expectContributionExactlyOnce(output, 1, 0, 1, 3, 0.75f);
    expectContributionExactlyOnce(output, 0, 1, 0, 2, 0.40f);
    expectContributionExactlyOnce(output, 1, 1, 1, 1, 0.60f);
    expectContributionExactlyOnce(output, 1, 2, 0, 1, 0.55f);
    expectContributionExactlyOnce(output, 0, 2, 1, 0, 0.45f);
}

TEST_F(
    Test__MoEExpertDispatchStage,
    GraphFrozenOwnerMapPublishesExactParticipantTargetsForRankBatching)
{
    auto plan = dynamicResidencyPlan();
    plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
    plan.placements = {placement({0, 0, 1, 1})};
    auto owner_map = std::make_shared<const MoEExpertOwnerMap>(
        MoEExpertOwnerMap::build(plan));

    auto indices = routingTensor({1, 2}, {0.0f, 2.0f});
    auto weights = routingTensor({1, 2}, {0.25f, 0.75f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(
        indices.get(),
        weights.get(),
        1,
        2,
        plan.placements.front(),
        plan.routed_tiers,
        &output);
    params.owner_map = owner_map;
    MoEExpertDispatchStage stage(std::move(params));

    ASSERT_TRUE(stage.execute(ctx_.get()));
    ASSERT_EQ(output.tiers.size(), 2u);
    ASSERT_EQ(output.tiers[0].entries.size(), 1u);
    ASSERT_EQ(output.tiers[1].entries.size(), 1u);
    const auto *expert_zero_owner = owner_map->ownerFor(4, 0);
    const auto *expert_two_owner = owner_map->ownerFor(4, 2);
    ASSERT_NE(expert_zero_owner, nullptr);
    ASSERT_NE(expert_two_owner, nullptr);
    EXPECT_EQ(
        output.tiers[0].entries[0].destination_participant,
        expert_zero_owner->owner_participant);
    EXPECT_EQ(
        output.tiers[1].entries[0].destination_participant,
        expert_two_owner->owner_participant);
    EXPECT_GE(output.tiers[0].entries[0].destination_participant, 0);
    EXPECT_GE(output.tiers[1].entries[0].destination_participant, 0);
}

TEST_F(
    Test__MoEExpertDispatchStage,
    LiveResidencyLeaseRoutesOneEpochWhileMigrationPublishesNext)
{
    DecodeExpertHistogramConfig histogram_config;
    histogram_config.num_layers = 5;
    histogram_config.num_experts = 4;
    histogram_config.top_k = 1;
    histogram_config.window_size = 4;
    histogram_config.sockets = {DeviceId::cuda(0), DeviceId::cpu()};
    histogram_config.ownership = MoELayeredExpertOwnership::uniform(
        5,
        2,
        {0, 0, 1, 1});
    auto histogram =
        std::make_unique<DecodeExpertHistogram>(histogram_config);
    const std::vector<uint64_t> counts{1, 100, 90, 0};
    histogram->mergeLayerCounts(
        4,
        counts.data(),
        static_cast<int>(counts.size()),
        false);

    MoERoutedExpertModelMetadata metadata;
    metadata.num_layers = 5;
    metadata.num_experts = 4;
    metadata.d_model = 8;
    metadata.routed_intermediate_size = 4;
    metadata.routed_quant_type = "F32";
    auto authority = std::make_shared<MoEOverlayResidencyAuthority>(
        MoEOverlayResidencyAuthority::Config{
            .initial_plan = dynamicResidencyPlan(),
            .model_metadata = metadata,
            .maintenance_mode = MoERebalanceRuntimeMode::Dynamic,
            .histogram = histogram.get(),
            .perf_device = "CUDA:0",
        });

    auto ticket_storage =
        std::make_shared<MoEOverlayDispatchTicketStorage>();
    ticket_storage->bindFixedCapacity(
        /*layer_idx=*/4,
        /*bucket_rows=*/1,
        /*top_k=*/1,
        /*d_model=*/8,
        DeviceId::cpu(),
        /*workspace_generation=*/41);
    auto &ticket = ticket_storage->ticket();
    ticket.header->logical_row_count = 1;
    ticket.routing_indices_fp32[0] = 2.0f;
    ticket.routing_weights_fp32[0] = 1.0f;

    MoEExpertDispatchOutput output;
    auto params = paramsFor(
        nullptr,
        nullptr,
        1,
        1,
        placement({0, 0, 1, 1}),
        dynamicResidencyPlan().routed_tiers,
        &output);
    params.continuation_domain = "gpu_hot";
    params.residency_authority = authority;
    params.ticket_storage = ticket_storage;
    MoEExpertDispatchStage stage(params);
    EXPECT_TRUE(stage.hasMoEOverlayCollectiveRuntimeParams());
    stage.updateMoEOverlayCollectiveRuntimeParams({
        .generation_id = 7u,
        .step_id = 11u,
        .execution_semantics =
            IComputeStage::MoEOverlayCollectiveRuntimeParams::
                ExecutionSemantics::GroupedVerifier,
        .mtp_depth = 2,
        .placement_epoch = 1u,
    });

    ASSERT_TRUE(stage.execute(ctx_.get()));
    ASSERT_EQ(output.residency_epoch, 1u);
    EXPECT_EQ(ticket.header->residency_epoch, 1u);
    ASSERT_NE(output.residency_lease, nullptr);
    EXPECT_EQ(authority->activeTicketCount(), 1u);
    expectContributionExactlyOnce(output, 1, 0, 0, 2, 1.0f);
    ASSERT_EQ(output.tiers[1].entries.size(), 1u);
    const int epoch_one_destination =
        output.tiers[1].entries[0].destination_participant;
    EXPECT_GE(epoch_one_destination, 0);

    AcceptingResidencyTransport transport;
    const auto transaction = authority->proposeFromHistogram();
    ASSERT_EQ(transaction.migrations.size(), 2u);
    const auto started = authority->beginApply(transaction, transport);
    EXPECT_EQ(started.status, MoEOverlayResidencyApplyStatus::Started);
    EXPECT_EQ(transport.stage_calls, 1);
    EXPECT_EQ(authority->activeTicketCount(), 1u);
    EXPECT_EQ(output.residency_epoch, 1u);

    const auto preparing = authority->advanceBackground();
    EXPECT_EQ(
        preparing.status,
        MoEOverlayResidencyApplyStatus::Preparing);
    EXPECT_EQ(authority->snapshot()->epoch, 1u);

    const auto publishing = authority->advanceBackground();
    ASSERT_EQ(
        publishing.status,
        MoEOverlayResidencyApplyStatus::Publishing)
        << publishing.error;
    EXPECT_EQ(authority->snapshot()->epoch, 1u);

    const auto published = authority->advanceBackground();
    ASSERT_EQ(
        published.status,
        MoEOverlayResidencyApplyStatus::Published)
        << published.error;
    EXPECT_EQ(authority->snapshot()->epoch, 2u);
    EXPECT_EQ(output.residency_epoch, 1u)
        << "The in-flight dispatch keeps its exact immutable owner map";
    EXPECT_EQ(ticket.header->residency_epoch, 1u);
    EXPECT_EQ(authority->activeTicketCount(), 1u);
    EXPECT_EQ(transport.stage_calls, 1);
    EXPECT_EQ(transport.prepare_calls, 1);
    EXPECT_EQ(transport.publication_calls, 1);
    EXPECT_EQ(transport.retire_calls, 0);

    ASSERT_TRUE(stage.execute(ctx_.get()));
    EXPECT_EQ(output.residency_epoch, 1u)
        << "Every graph in one MTP sequence must retain its admitted epoch";
    EXPECT_EQ(ticket.header->residency_epoch, 1u);
    expectContributionExactlyOnce(output, 1, 0, 0, 2, 1.0f);

    output.residency_lease.reset();
    ASSERT_EQ(authority->activeTicketCount(), 0u);
    EXPECT_EQ(transport.retire_calls, 0)
        << "Inference return must not run maintenance cleanup";
    EXPECT_EQ(
        authority->advanceBackground().status,
        MoEOverlayResidencyApplyStatus::Idle);
    EXPECT_EQ(transport.retire_calls, 1);

    EXPECT_FALSE(stage.execute(ctx_.get()))
        << "A retired pinned epoch must fail instead of falling forward to current";
    EXPECT_EQ(authority->activeTicketCount(), 0u);

    stage.updateMoEOverlayCollectiveRuntimeParams({
        .generation_id = 7u,
        .step_id = 12u,
        .execution_semantics =
            IComputeStage::MoEOverlayCollectiveRuntimeParams::
                ExecutionSemantics::Decode,
        .mtp_depth = -1,
        .placement_epoch = 2u,
    });
    ASSERT_TRUE(stage.execute(ctx_.get()));
    EXPECT_EQ(output.residency_epoch, 2u);
    EXPECT_EQ(ticket.header->residency_epoch, 2u);
    EXPECT_EQ(authority->activeTicketCount(), 1u);
    expectContributionExactlyOnce(output, 0, 0, 0, 2, 1.0f);
    ASSERT_EQ(output.tiers[0].entries.size(), 1u);
    EXPECT_GE(output.tiers[0].entries[0].destination_participant, 0);
    EXPECT_NE(
        output.tiers[0].entries[0].destination_participant,
        epoch_one_destination)
        << "The next dispatch must consume the newly published epoch owner map";
    output.residency_lease.reset();
    EXPECT_EQ(authority->activeTicketCount(), 0u);
}

TEST_F(Test__MoEExpertDispatchStage, AdvertisesArenaInputContractForHostDispatch)
{
    auto indices = routingTensor({1, 2}, {0.0f, 1.0f});
    auto weights = routingTensor({1, 2}, {0.75f, 0.25f});
    auto hidden = TestTensorFactory::createFP32({1, 8});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), 1, 2,
                            placement({0, 1}),
                            {tier("hot", "gpu"), tier("cold", "cpu", true)},
                            &output);
    params.hidden = hidden.get();
    params.routing_indices_buffer_id = BufferId::MOE_EXPERT_INDICES;
    params.routing_weights_buffer_id = BufferId::MOE_EXPERT_WEIGHTS;
    params.hidden_buffer_id = BufferId::NORMALIZED;

    MoEExpertDispatchStage stage(params);
    const auto contract = stage.bufferContract();

    EXPECT_TRUE(hasInputBinding(contract, BufferId::MOE_EXPERT_INDICES));
    EXPECT_TRUE(hasInputBinding(contract, BufferId::MOE_EXPERT_WEIGHTS));
    EXPECT_TRUE(hasInputBinding(contract, BufferId::NORMALIZED));
}

TEST_F(Test__MoEExpertDispatchStage, ArenaCapacityRoutingBuffersUseLivePrefixRows)
{
    constexpr int seq_len = 2;
    constexpr int capacity = 4;
    constexpr int top_k = 2;
    auto indices = routingTensor({capacity, top_k}, {0.0f, 1.0f,
                                                     2.0f, 3.0f,
                                                     0.0f, 0.0f,
                                                     0.0f, 0.0f});
    auto weights = routingTensor({capacity, top_k}, {0.25f, 0.75f,
                                                     0.40f, 0.60f,
                                                     0.0f, 0.0f,
                                                     0.0f, 0.0f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 1, 0, 1}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);
    MoEExpertDispatchStage stage(params);

    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_EQ(output.tiers[0].entries.size(), 2u);
    EXPECT_EQ(output.tiers[1].entries.size(), 2u);
    EXPECT_EQ(output.tiers[0].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0, 1}));
}

TEST_F(Test__MoEExpertDispatchStage, CapturedTicketRoutesOnlyLogicalPrefixAndDeclaresNoTensorCoherenceInputs)
{
    constexpr int bucket_rows = 4;
    constexpr int logical_rows = 2;
    constexpr int top_k = 2;
    auto ticket_storage =
        std::make_shared<MoEOverlayDispatchTicketStorage>();
    ticket_storage->bindFixedCapacity(
        /*layer_idx=*/4,
        bucket_rows,
        top_k,
        /*d_model=*/8,
        DeviceId::cpu(),
        /*workspace_generation=*/17);
    auto &ticket = ticket_storage->ticket();
    ticket.header->logical_row_count = logical_rows;

    const std::vector<float> indices{
        0.0f, 1.0f,
        2.0f, 3.0f,
        99.0f, 99.0f,
        99.0f, 99.0f,
    };
    const std::vector<float> weights{
        0.25f, 0.75f,
        0.40f, 0.60f,
        123.0f, 123.0f,
        123.0f, 123.0f,
    };
    std::copy(
        indices.begin(), indices.end(), ticket.routing_indices_fp32);
    std::copy(
        weights.begin(), weights.end(), ticket.routing_weights_fp32);

    MoEExpertDispatchOutput output;
    auto params = paramsFor(
        nullptr,
        nullptr,
        bucket_rows,
        top_k,
        placement({0, 1, 0, 1}),
        {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
        &output);
    params.ticket_storage = ticket_storage;
    params.routing_indices_buffer_id = BufferId::MOE_EXPERT_INDICES;
    params.routing_weights_buffer_id = BufferId::MOE_EXPERT_WEIGHTS;
    params.hidden_buffer_id = BufferId::NORMALIZED;

    MoEExpertDispatchStage stage(params);
    EXPECT_FALSE(stage.hasMoEOverlayCollectiveRuntimeParams());
    ASSERT_TRUE(stage.execute(ctx_.get()));

    EXPECT_EQ(output.seq_len, bucket_rows);
    EXPECT_EQ(output.logical_seq_len, logical_rows);
    EXPECT_EQ(output.ticket_lifetime, ticket_storage);
    EXPECT_EQ(output.residency_epoch, 1u);
    EXPECT_EQ(ticket.header->residency_epoch, 1u);
    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_EQ(output.tiers[0].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[0].entries.size(), 2u);
    EXPECT_EQ(output.tiers[1].entries.size(), 2u);
    EXPECT_TRUE(stage.supportsPaddedPrefillGraphCapturePreflight());
    EXPECT_TRUE(stage.supportsPaddedPrefillRealLengthContract());
    EXPECT_TRUE(stage.bufferContract().inputs.empty());
}

TEST_F(
    Test__MoEExpertDispatchStage,
    CapturedTicketPublishesWholeBatchesInEveryProductionPhase)
{
    const ScopedPublicationWaitTiming timing;
    struct Case
    {
        ExpertHistogramSource source;
        int logical_rows;
        int bucket_rows;
        const char *timer_phase;
    };
    for (const auto &item : std::array{
             Case{ExpertHistogramSource::DecodeToken, 1, 4, "decode"},
             Case{ExpertHistogramSource::PrefillChunk, 2, 4, "prefill"},
             Case{ExpertHistogramSource::GroupedVerifier, 2, 4, "grouped_verifier"},
             Case{ExpertHistogramSource::GroupedVerifier, 1, 1, "grouped_verifier"}})
    {
        const auto phase = item.source;
        SCOPED_TRACE(static_cast<int>(phase));
        SCOPED_TRACE(item.logical_rows);
        PerfStatsCollector::reset();
        const int bucket_rows = item.bucket_rows;
        const int logical_rows = item.logical_rows;
        constexpr int top_k = 2;
        auto ticket_storage =
            std::make_shared<MoEOverlayDispatchTicketStorage>();
        ticket_storage->bindFixedCapacity(
            /*layer_idx=*/4,
            bucket_rows,
            top_k,
            /*d_model=*/8,
            DeviceId::cpu(),
            /*workspace_generation=*/29);
        auto &ticket = ticket_storage->ticket();
        ticket.header->logical_row_count = logical_rows;

        const std::vector<float> indices{
            3.0f, 1.0f,
            3.0f, 2.0f,
            99.0f, 99.0f,
            99.0f, 99.0f,
        };
        const std::vector<float> weights{
            0.75f, 0.25f,
            0.60f, 0.40f,
            123.0f, 123.0f,
            123.0f, 123.0f,
        };
        std::copy_n(indices.begin(), static_cast<size_t>(bucket_rows) * top_k,
            ticket.routing_indices_fp32);
        std::copy_n(weights.begin(), static_cast<size_t>(bucket_rows) * top_k,
            ticket.routing_weights_fp32);

        DecodeExpertHistogramConfig histogram_config;
        histogram_config.num_layers = 5;
        histogram_config.num_experts = 4;
        histogram_config.top_k = top_k;
        histogram_config.window_size = 8;
        histogram_config.sockets = {DeviceId::cpu()};
        histogram_config.ownership = MoELayeredExpertOwnership::uniform(
            /*num_layers=*/5,
            /*participant_count=*/1,
            {0, 0, 0, 0});
        llaminar2::test::admitObservedExpertDemand(histogram_config,
            {.target_rows = 8, .max_transaction_rows = static_cast<uint32_t>(bucket_rows), .top_k = top_k}, 1);
        DecodeExpertHistogram histogram(std::move(histogram_config));

        MoEExpertDispatchOutput output;
        auto params = paramsFor(
            nullptr,
            nullptr,
            bucket_rows,
            top_k,
            placement({0, 1, 0, 1}),
            {tier("tier_0", "gpu_domain"),
             tier("tier_1", "cpu_domain")},
            &output);
        params.ticket_storage = ticket_storage;
        params.routing_evidence_publication =
            MoEExpertDispatchStage::RoutingEvidencePublication{
                .histogram = &histogram,
                .source = phase,
            };

        MoEExpertDispatchStage stage(std::move(params));
        ASSERT_TRUE(stage.execute(ctx_.get()));
        expectPublicationWaitPhase(item.timer_phase);

        EXPECT_EQ(output.residency_epoch, 1u);
        EXPECT_EQ(ticket.header->residency_epoch, 1u);
        const std::vector<uint64_t> expected = logical_rows == 1
            ? std::vector<uint64_t>{0, 1, 0, 1} : std::vector<uint64_t>{0, 1, 1, 2};
        EXPECT_EQ(histogram.windowTokenCount(), logical_rows);
        for (const auto source : {ExpertHistogramSource::DecodeToken,
                                 ExpertHistogramSource::PrefillChunk,
                                 ExpertHistogramSource::GroupedVerifier})
            EXPECT_EQ(histogram.layerHistogram(source, 4),
                source == phase ? expected
                                : (std::vector<uint64_t>{0, 0, 0, 0}));
        EXPECT_EQ(
            histogram.layerHistogram(4),
            expected);

        const auto frozen = histogram.freezeAndRotateWindow();
        ASSERT_TRUE(frozen.valid());
        EXPECT_EQ(frozen.token_count, logical_rows);
        EXPECT_EQ(frozen.source_token_counts[expertHistogramProductionSourceIndex(phase)], logical_rows);
        const auto &demand = frozen.validatedView().transactionDemand();
        ASSERT_EQ(demand.layerTransactions(4).size(), 1u);
        EXPECT_EQ(demand.layerTransactions(4)[0].phase, phase);
        EXPECT_EQ(demand.routes(4, 0).logical_rows, logical_rows);
        EXPECT_EQ(demand.routes(4, 0).expert_ids[0], 3);
        EXPECT_EQ(demand.routes(4, 0).expert_ids[logical_rows * top_k - 1], logical_rows == 1 ? 1 : 2);
    }
}

/** @test Missing phase evidence cannot be guessed from a one-row or padded ticket. */
TEST_F(Test__MoEExpertDispatchStage, CapturedTicketPublicationWaitWithoutPhaseIsUnknown)
{
    const ScopedPublicationWaitTiming timing;
    for (const int bucket_rows : {1, 4})
    {
        SCOPED_TRACE(bucket_rows);
        PerfStatsCollector::reset();
        auto storage = std::make_shared<MoEOverlayDispatchTicketStorage>();
        storage->bindFixedCapacity(4, bucket_rows, 2, 8, DeviceId::cpu(), 17);
        auto &ticket = storage->ticket();
        ticket.header->logical_row_count = 1;
        ticket.routing_indices_fp32[0] = 0.0f;
        ticket.routing_indices_fp32[1] = 1.0f;
        ticket.routing_weights_fp32[0] = 0.75f;
        ticket.routing_weights_fp32[1] = 0.25f;
        MoEExpertDispatchOutput output;
        auto params = paramsFor(nullptr, nullptr, bucket_rows, 2,
            placement({0, 1, 0, 1}),
            {tier("gpu", "gpu_domain"), tier("cpu", "cpu_domain")}, &output);
        params.ticket_storage = storage;
        ASSERT_FALSE(params.routing_evidence_publication.has_value());
        MoEExpertDispatchStage stage(std::move(params));
        ASSERT_TRUE(stage.execute(ctx_.get()));
        expectPublicationWaitPhase("unknown");
    }
}

TEST_F(
    Test__MoEExpertDispatchStage,
    CapturedTicketRejectsSyntheticPhaseAsProductionEvidence)
{
    auto ticket_storage =
        std::make_shared<MoEOverlayDispatchTicketStorage>();
    ticket_storage->bindFixedCapacity(
        /*layer_idx=*/4,
        /*bucket_rows=*/2,
        /*top_k=*/1,
        /*d_model=*/8,
        DeviceId::cpu(),
        /*workspace_generation=*/31);

    DecodeExpertHistogramConfig histogram_config;
    histogram_config.num_layers = 5;
    histogram_config.num_experts = 2;
    histogram_config.top_k = 1;
    histogram_config.window_size = 4;
    histogram_config.sockets = {DeviceId::cpu()};
    histogram_config.ownership = MoELayeredExpertOwnership::uniform(
        5,
        1,
        {0, 0});
    DecodeExpertHistogram histogram(std::move(histogram_config));

    MoEExpertDispatchOutput output;
    auto params = paramsFor(
        nullptr,
        nullptr,
        2,
        1,
        placement({0, 1}),
        {tier("tier_0", "domain_0"), tier("tier_1", "domain_1")},
        &output);
    params.ticket_storage = ticket_storage;
    params.routing_evidence_publication =
        MoEExpertDispatchStage::RoutingEvidencePublication{
            .histogram = &histogram,
            .source = ExpertHistogramSource::SyntheticTest,
        };

    EXPECT_THROW(
        MoEExpertDispatchStage(std::move(params)),
        std::invalid_argument);
}

TEST_F(Test__MoEExpertDispatchStage, CapturedTicketRejectsOutOfRangeLogicalRowCount)
{
    auto ticket_storage =
        std::make_shared<MoEOverlayDispatchTicketStorage>();
    ticket_storage->bindFixedCapacity(
        /*layer_idx=*/4,
        /*bucket_rows=*/4,
        /*top_k=*/2,
        /*d_model=*/8,
        DeviceId::cpu(),
        /*workspace_generation=*/3);
    ticket_storage->ticket().header->logical_row_count = 5;

    MoEExpertDispatchOutput output;
    auto params = paramsFor(
        nullptr,
        nullptr,
        4,
        2,
        placement({0, 1}),
        {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
        &output);
    params.ticket_storage = ticket_storage;

    MoEExpertDispatchStage stage(params);
    EXPECT_FALSE(stage.execute(ctx_.get()));
}

TEST_F(Test__MoEExpertDispatchStage, DecodeOneTokenWorksNaturally)
{
    constexpr int seq_len = 1;
    constexpr int top_k = 3;
    auto indices = routingTensor({seq_len, top_k}, {0.0f, 2.0f, 3.0f});
    auto weights = routingTensor({seq_len, top_k}, {0.10f, 0.20f, 0.70f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 1, 0, 1}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);

    MoEExpertDispatchStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_EQ(output.tiers[0].token_rows, (std::vector<int>{0}));
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0}));
    EXPECT_EQ(output.tiers[0].entries.size(), 2u);
    EXPECT_EQ(output.tiers[1].entries.size(), 1u);
    expectContributionExactlyOnce(output, 0, 0, 0, 0, 0.10f);
    expectContributionExactlyOnce(output, 0, 0, 1, 2, 0.20f);
    expectContributionExactlyOnce(output, 1, 0, 2, 3, 0.70f);
}

TEST_F(Test__MoEExpertDispatchStage, PrefillTransferMetadataMarksNonContinuationTiersSparse)
{
    constexpr int seq_len = 4;
    constexpr int top_k = 2;
    auto indices = routingTensor({seq_len, top_k}, {0.0f, 1.0f,
                                                    2.0f, 3.0f,
                                                    4.0f, 5.0f,
                                                    0.0f, 5.0f});
    auto weights = routingTensor({seq_len, top_k}, {0.5f, 0.5f,
                                                    0.5f, 0.5f,
                                                    0.5f, 0.5f,
                                                    0.5f, 0.5f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 0, 1, 1, 2, 2}),
                            {tier("hottest", "cuda_fast"),
                             tier("hot", "rocm_hot"),
                             tier("cold", "cpu_cold", true)},
                            &output);
    params.continuation_domain = "cuda_fast";

    MoEExpertDispatchStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 3u);
    EXPECT_FALSE(output.tiers[0].transfer_required);
    EXPECT_EQ(output.tiers[0].transfer_mode, MoEExpertTransferMode::None);
    EXPECT_TRUE(output.tiers[1].transfer_required);
    EXPECT_EQ(output.tiers[1].transfer_mode, MoEExpertTransferMode::SparseTokenRows);
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{1}));
    EXPECT_TRUE(output.tiers[2].transfer_required);
    EXPECT_EQ(output.tiers[2].transfer_mode, MoEExpertTransferMode::SparseTokenRows);
    EXPECT_EQ(output.tiers[2].token_rows, (std::vector<int>{2, 3}));

    const size_t hidden_row_bytes = 8u * sizeof(float);
    const size_t routing_row_bytes = top_k * 2u * sizeof(float);
    EXPECT_EQ(output.tiers[2].transfer_volume.outbound_bytes,
              2u * (hidden_row_bytes + routing_row_bytes));
    EXPECT_EQ(output.tiers[2].transfer_volume.return_bytes,
              2u * hidden_row_bytes);
    EXPECT_LT(output.estimatedTransferBytes(), output.denseTransferBytes());
}

TEST_F(Test__MoEExpertDispatchStage, DecodeTransferMetadataUsesOneTokenFastPath)
{
    constexpr int seq_len = 1;
    constexpr int top_k = 2;
    auto indices = routingTensor({seq_len, top_k}, {0.0f, 3.0f});
    auto weights = routingTensor({seq_len, top_k}, {0.25f, 0.75f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 0, 1, 1}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold", true)},
                            &output);
    params.continuation_domain = "gpu_hot";

    MoEExpertDispatchStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_FALSE(output.tiers[0].transfer_required);
    EXPECT_TRUE(output.tiers[1].transfer_required);
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0}));
    EXPECT_EQ(output.tiers[1].transfer_mode, MoEExpertTransferMode::DecodeOneToken);
    EXPECT_EQ(output.tiers[1].transfer_volume.outbound_bytes,
              8u * sizeof(float) + top_k * 2u * sizeof(float));
    EXPECT_EQ(output.tiers[1].transfer_volume.return_bytes,
              8u * sizeof(float));
}

TEST_F(Test__MoEExpertDispatchStage, DenseTransferCompatibilityModeReportsFullSequenceBytes)
{
    constexpr int seq_len = 3;
    constexpr int top_k = 2;
    auto indices = routingTensor({seq_len, top_k}, {0.0f, 1.0f,
                                                    0.0f, 1.0f,
                                                    0.0f, 1.0f});
    auto weights = routingTensor({seq_len, top_k}, {0.5f, 0.5f,
                                                    0.5f, 0.5f,
                                                    0.5f, 0.5f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 1}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold", true)},
                            &output);
    params.continuation_domain = "gpu_hot";
    params.transfer_mode = MoEExpertTransferMode::DenseFullSequence;

    MoEExpertDispatchStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 2u);
    EXPECT_TRUE(output.tiers[1].transfer_required);
    EXPECT_EQ(output.tiers[1].transfer_mode, MoEExpertTransferMode::DenseFullSequence);
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(output.tiers[1].transfer_volume.totalBytes(),
              output.tiers[1].transfer_volume.denseTotalBytes());
}

TEST_F(Test__MoEExpertDispatchStage, FlatPrefillThreeTiersRoutesEveryContributionOnce)
{
    constexpr int seq_len = 2;
    constexpr int top_k = 3;
    auto indices = routingTensor({seq_len * top_k}, {0.0f, 1.0f, 2.0f,
                                                     3.0f, 4.0f, 5.0f});
    auto weights = routingTensor({seq_len * top_k}, {0.11f, 0.12f, 0.13f,
                                                     0.21f, 0.22f, 0.23f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), seq_len, top_k,
                            placement({0, 1, 2, 0, 1, 2}),
                            {tier("hottest", "cuda_fast"),
                             tier("warm", "rocm_warm"),
                             tier("cold", "cpu_cold")},
                            &output);

    MoEExpertDispatchStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    ASSERT_EQ(output.tiers.size(), 3u);
    EXPECT_EQ(output.tiers[0].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[1].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[2].token_rows, (std::vector<int>{0, 1}));
    EXPECT_EQ(output.tiers[0].entries.size(), 2u);
    EXPECT_EQ(output.tiers[1].entries.size(), 2u);
    EXPECT_EQ(output.tiers[2].entries.size(), 2u);

    expectContributionExactlyOnce(output, 0, 0, 0, 0, 0.11f);
    expectContributionExactlyOnce(output, 1, 0, 1, 1, 0.12f);
    expectContributionExactlyOnce(output, 2, 0, 2, 2, 0.13f);
    expectContributionExactlyOnce(output, 0, 1, 0, 3, 0.21f);
    expectContributionExactlyOnce(output, 1, 1, 1, 4, 0.22f);
    expectContributionExactlyOnce(output, 2, 1, 2, 5, 0.23f);
}

TEST_F(Test__MoEExpertDispatchStage, InvalidExpertIdFailsClearly)
{
    auto indices = routingTensor({2, 2}, {0.0f, 1.0f,
                                          99.0f, 2.0f});
    auto weights = routingTensor({2, 2}, {0.1f, 0.2f,
                                          0.3f, 0.4f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), 2, 2,
                            placement({0, 1, 0}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);

    MoEExpertDispatchStage stage(params);
    EXPECT_FALSE(stage.execute(ctx_.get()));
}

TEST_F(Test__MoEExpertDispatchStage, MissingPlacementFailsClearly)
{
    auto indices = routingTensor({1, 2}, {0.0f, 1.0f});
    auto weights = routingTensor({1, 2}, {0.5f, 0.5f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), 1, 2,
                            std::nullopt,
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);

    MoEExpertDispatchStage stage(params);
    EXPECT_FALSE(stage.execute(ctx_.get()));
}

TEST_F(Test__MoEExpertDispatchStage, RejectsTransposedMatrixRoutingShape)
{
    auto indices = routingTensor({2, 3}, {0.0f, 1.0f, 2.0f,
                                          0.0f, 1.0f, 2.0f});
    auto weights = routingTensor({2, 3}, {0.1f, 0.2f, 0.3f,
                                          0.4f, 0.5f, 0.6f});
    MoEExpertDispatchOutput output;
    auto params = paramsFor(indices.get(), weights.get(), 3, 2,
                            placement({0, 1, 0}),
                            {tier("hot", "gpu_hot"), tier("cold", "cpu_cold")},
                            &output);

    MoEExpertDispatchStage stage(params);
    EXPECT_FALSE(stage.execute(ctx_.get()));
}

TEST_F(Test__MoEExpertDispatchStage, AdvertisesCpuOnlyBackendSupport)
{
    MoEExpertDispatchOutput output;
    auto params = paramsFor(nullptr, nullptr, 1, 1,
                            placement({0}),
                            {tier("hot", "gpu_hot")},
                            &output);
    MoEExpertDispatchStage stage(params);

    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
    EXPECT_FALSE(stage.supportsBackend(ComputeBackendType::GPU_CUDA));
    EXPECT_FALSE(stage.supportsBackend(ComputeBackendType::GPU_ROCM));
}

TEST_F(Test__MoEExpertDispatchStage, FactoryCreatesDispatchStage)
{
    MoEExpertDispatchOutput output;
    MoEExpertDispatchStage::Params params;
    params.device_id = DeviceId::cpu();
    params.seq_len = 1;
    params.top_k = 1;
    params.d_model = 8;
    params.placement = placement({0});
    params.routed_tiers = {tier("hot", "gpu_hot")};
    params.output = &output;

    auto stage = ComputeStageFactory::createMoEExpertDispatch(params);
    ASSERT_NE(stage, nullptr);
    EXPECT_EQ(stage->type(), ComputeStageType::MOE_EXPERT_DISPATCH);
    EXPECT_STREQ(computeStageTypeName(stage->type()), "MOE_EXPERT_DISPATCH");
}

/** @test Original TP root alone publishes logical demand while every peer dispatches live work. */
TEST_F(Test__MoEExpertDispatchStage, CapturedTicketTPHistoryHasOneOriginalPublisher)
{
    for (const bool retain_transactions : {false, true})
    for (const int degree : {2, 4, 8})
    for (const auto phase : {ExpertHistogramSource::PrefillChunk,
                            ExpertHistogramSource::DecodeToken,
                            ExpertHistogramSource::GroupedVerifier})
    {
        SCOPED_TRACE(retain_transactions);
        SCOPED_TRACE(degree);
        SCOPED_TRACE(static_cast<int>(phase));
        constexpr int bucket = 16;
        DecodeExpertHistogramConfig config;
        config.num_layers = 5;
        config.num_experts = 4;
        config.top_k = 2;
        config.window_size = 32;
        config.sockets = {DeviceId::cpu()};
        config.ownership = MoELayeredExpertOwnership::uniform(5, 1, {0, 0, 0, 0});
        // Host Observe updates marginals without allocating Dynamic's
        // transaction-demand storage.
        if (retain_transactions)
            admitObservedExpertDemand(config,
                {.target_rows = 32, .max_transaction_rows = bucket, .top_k = 2}, 1);
        DecodeExpertHistogram histogram(std::move(config));
        std::vector<std::shared_ptr<MoEOverlayDispatchTicketStorage>> tickets;
        std::vector<MoEExpertDispatchOutput> outputs(degree);
        std::vector<std::unique_ptr<MoEExpertDispatchStage>> stages;
        // IDs are original logical participants, not assumed device ordinals.
        const int root = 100 + 2 * (degree - 1);
        for (int i = 0; i < degree; ++i)
        {
            auto ticket = std::make_shared<MoEOverlayDispatchTicketStorage>();
            ticket->bindFixedCapacity(4, bucket, 2, 8, DeviceId::cpu(), 29);
            auto params = paramsFor(nullptr, nullptr, bucket, 2,
                placement({0, 1, 0, 1}), {tier("gpu", "gpu_domain"), tier("cpu", "cpu_domain")}, &outputs[i]);
            params.ticket_storage = ticket;
            params.routing_evidence_publication = MoEExpertDispatchStage::RoutingEvidencePublication{
                .histogram = &histogram,
                .producer_role = selectMoEContinuationHistogramProducerRole(100 + 2 * i, root),
                .source = phase};
            stages.push_back(std::make_unique<MoEExpertDispatchStage>(std::move(params)));
            tickets.push_back(std::move(ticket));
        }
        // Reuse the same stage/ticket topology across empty, partial and full
        // grouped rows. Poison physical suffixes must never enter any dispatch.
        for (const int rows : phase == ExpertHistogramSource::DecodeToken
                 ? std::vector<int>{1, 1, 1}
                 : std::vector<int>{1, 3, 0, 2, 4, 9, 16, 2})
        {
            SCOPED_TRACE(rows);
            histogram.resetWindow();
            for (auto &storage : tickets)
            {
                auto &ticket = storage->ticket();
                ticket.header->logical_row_count = rows;
                for (int row = 0; row < bucket; ++row)
                for (int k = 0; k < 2; ++k)
                {
                    ticket.routing_indices_fp32[2 * row + k] = row < rows ? float(2 + k) : 99.0f;
                    ticket.routing_weights_fp32[2 * row + k] = row < rows ? 0.5f : 123.0f;
                }
            }
            // The original root may arrive before or after peers. No entire
            // forward is serialized; each actual dispatch runs independently.
            std::vector<std::future<bool>> running;
            for (int i = 0; i < degree; ++i)
                running.push_back(std::async(std::launch::async, [&, i] { return stages[i]->execute(nullptr); }));
            if (rows == 0)
            {
                // An authenticated empty ticket (nonzero residency epoch) is
                // live work of zero rows: every participant completes it,
                // no demand is published and the output carries zero rows.
                for (auto &result : running) EXPECT_TRUE(result.get());
                EXPECT_EQ(histogram.windowTokenCount(), 0);
                for (const auto &output : outputs) EXPECT_EQ(output.logical_seq_len, 0);
                continue;
            }
            for (auto &result : running) ASSERT_TRUE(result.get());
            EXPECT_EQ(histogram.windowTokenCount(), rows);
            EXPECT_EQ(histogram.layerHistogram(4), (std::vector<uint64_t>{0, 0, uint64_t(rows), uint64_t(rows)}));
            for (int i = 0; i < degree; ++i)
            {
                ASSERT_EQ(outputs[i].logical_seq_len, rows);
                ASSERT_EQ(outputs[i].tiers.size(), 2u);
                EXPECT_EQ(outputs[i].tiers[0].entries.size(), size_t(rows));
                EXPECT_EQ(outputs[i].tiers[1].entries.size(), size_t(rows));
                for (int row = 0; row < rows; ++row)
                {
                    expectContributionExactlyOnce(outputs[i], 0, row, 0, 2, 0.5f);
                    expectContributionExactlyOnce(outputs[i], 1, row, 1, 3, 0.5f);
                }
            }
            if (rows)
            {
                const auto frozen = histogram.freezeAndRotateWindow();
                ASSERT_TRUE(frozen.valid());
                if (!retain_transactions)
                {
                    EXPECT_THROW((void)frozen.validatedView().transactionDemand(), std::logic_error);
                    continue;
                }
                const auto &demand = frozen.validatedView().transactionDemand();
                ASSERT_EQ(demand.layerTransactions(4).size(), 1u);
                EXPECT_EQ(demand.layerTransactions(4)[0].phase, phase);
                EXPECT_EQ(demand.routes(4, 0).logical_rows, unsigned(rows));
            }
        }
    }
}

/** @test Publication identity and invalid original IDs cannot alias another cached boundary. */
TEST_F(Test__MoEExpertDispatchStage, CapturedTicketTPHistoryIdentityAndMissingOwnerReject)
{
    EXPECT_THROW((void)selectMoEContinuationHistogramProducerRole(-1, 7), std::invalid_argument);
    EXPECT_THROW((void)selectMoEContinuationHistogramProducerRole(7, -1), std::invalid_argument);
    DecodeExpertHistogramConfig config;
    config.num_layers = 5; config.num_experts = 4; config.top_k = 2;
    config.window_size = 8; config.sockets = {DeviceId::cpu()};
    config.ownership = MoELayeredExpertOwnership::uniform(5, 1, {0, 0, 0, 0});
    DecodeExpertHistogram first(config), second(config);
    auto ticket = std::make_shared<MoEOverlayDispatchTicketStorage>();
    ticket->bindFixedCapacity(4, 4, 2, 8, DeviceId::cpu(), 31);
    MoEExpertDispatchOutput output;
    const auto make = [&](DecodeExpertHistogram *histogram, MoERuntimeHistogramProducerRole role, ExpertHistogramSource phase) {
        auto params = paramsFor(nullptr, nullptr, 4, 2, placement({0, 1, 0, 1}),
            {tier("gpu", "gpu_domain"), tier("cpu", "cpu_domain")}, &output);
        params.ticket_storage = ticket;
        params.routing_evidence_publication = MoEExpertDispatchStage::RoutingEvidencePublication{
            .histogram = histogram, .producer_role = role, .source = phase};
        return params;
    };
    using Role = MoERuntimeHistogramProducerRole;
    MoEExpertDispatchStage original(make(&first, Role::ProductionDecode, ExpertHistogramSource::PrefillChunk));
    MoEExpertDispatchStage same(make(&first, Role::ProductionDecode, ExpertHistogramSource::PrefillChunk));
    MoEExpertDispatchStage peer(make(&first, Role::NotProducer, ExpertHistogramSource::PrefillChunk));
    MoEExpertDispatchStage foreign(make(&second, Role::ProductionDecode, ExpertHistogramSource::PrefillChunk));
    MoEExpertDispatchStage verifier(make(&first, Role::ProductionDecode, ExpertHistogramSource::GroupedVerifier));
    EXPECT_EQ(original.graphCaptureVariantSignature(), same.graphCaptureVariantSignature());
    EXPECT_NE(original.graphCaptureVariantSignature(), peer.graphCaptureVariantSignature());
    EXPECT_NE(original.graphCaptureVariantSignature(), foreign.graphCaptureVariantSignature());
    EXPECT_NE(original.graphCaptureVariantSignature(), verifier.graphCaptureVariantSignature());
    EXPECT_THROW(MoEExpertDispatchStage(make(&first, static_cast<Role>(255), ExpertHistogramSource::DecodeToken)), std::invalid_argument);
}

} // namespace llaminar2::test
