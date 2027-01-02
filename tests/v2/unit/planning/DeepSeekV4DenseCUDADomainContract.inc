/**
 * @file DeepSeekV4DenseCUDADomainContract.inc
 * @brief Device-free ownership boundary checks for the native DeepSeek-V4 continuation.
 *
 * The topology fixture names observed endpoints but never loads a GPU backend.
 * Physical source geometry limits participant counts; a successful two-member
 * fixture does not establish a fixed-width cohort requirement.
 */
#include "../../mocks/MockLocalTPContext.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4GraphConfigBuilder.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/deepseek4/DeepSeekV4ResidentRoots.h"
#include "models/deepseek4/DeepSeekV4DenseCUDADomain.h"
#include "models/deepseek4/DeepSeekV4MappedWidths.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PostRouterLineage.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "memory/CPUSerialExpertStorageLayout.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "models/deepseek4/DeepSeekV4ResidentAdmission.h"
#include "models/deepseek4/DeepSeekV4RouterDeclaration.h"
#include "../models/deepseek4/DeepSeekV4MetadataFixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace
{
/** @return One authored continuation after rank-local ownership resolution in the fixture. */
MoERoutedExpertPlacementPlan denseDeepSeekPlacement(int width)
{
    MoERoutedExpertPlacementPlan plan;
    plan.enabled = true;
    plan.topology = RoutedExpertPlacementTopology::SingleDomain;
    plan.continuation_domain = plan.shared_expert_domain = plan.base_model_domain = "main";
    plan.continuation_domain_spec.domain = "main";
    plan.continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
    auto &domain = plan.domains.emplace_back();
    domain.name = "main";
    domain.scope = ExecutionDomainScope::RANK_LOCAL;
    domain.backend = CollectiveBackendType::NCCL;
    domain.owner_rank = 3;
    domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
    constexpr int numa = 7;
    for (int ordinal = 0; ordinal < width; ++ordinal)
    {
        domain.participants.push_back(GlobalDeviceAddress::fromLocalDeviceId(DeviceId::cuda(ordinal + 4), "node", numa));
        domain.world_ranks.push_back(domain.owner_rank);
    }
    plan.routed_tiers.emplace_back().domain = "main";
    return plan;
}

/** @brief Supply original directory metadata to the production config validator without loading weights. */
class DeepSeekV4DirectoryModel final : public test::MockModelContext
{
public:
    /** @return Real architecture identifier exposed by the metadata fixture. */
    const std::string &architecture() const override { return directory_.architecture; }
    /** @return Original GGUF geometry with sufficient groups for a non-power-of-two domain. */
    const GGUFModel *ggufDirectory() const noexcept override { return &directory_; }
private:
    const GGUFModel directory_ = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .expert_intermediate = 256});
};
}

/** @test Exercise the orchestrator's virtual root contract, not just its schema helper. */
TEST(DeepSeekV4TopologyAdmission, GraphBuilderAuthenticatesResidentAndGenericRoots)
{
    auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(denseDeepSeekPlacement(2));
    test::MockLocalTPContext tp;
    tp.setDevices(plan->domains.front().participants);
    GraphConfig cfg;
    cfg.default_device = DeviceId::cuda(4);
    cfg.max_seq_len = 512;
    DeepSeekV4GraphConfigBuilder::populateFromDirectory(test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .expert_intermediate = 256}), cfg);
    cfg.tp_ctx = &tp;
    cfg.moe.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
    cfg.moe.routed_expert_plan = plan;
    const DeepSeekV4Graph resident(cfg);
    const IGraphBuilder &builder = resident;
    const auto live = [](BufferId id) {
        return id != BufferId::Q_PROJ && id != BufferId::ATTN_OUTPUT &&
            std::ranges::find(residentRetiredRoots, id) == residentRetiredRoots.end();
    };
    ASSERT_TRUE(builder.validateCoreActivationRoots(live));
    for (auto retired : residentRetiredRoots)
        EXPECT_FALSE(builder.validateCoreActivationRoots([&](BufferId id) { return live(id) || id == retired; }));
    for (auto required : {deepseek4::DSV4_Q, deepseek4::DSV4_ATTN, BufferId::ATTN_PROJ,
                          BufferId::MOE_GATE_SCRATCH, BufferId::MOE_SHARED_EXPERT_OUTPUT})
        EXPECT_FALSE(builder.validateCoreActivationRoots([&](BufferId id) { return live(id) && id != required; }));

    cfg.tp_ctx = nullptr;
    cfg.moe.routed_expert_plan.reset();
    const DeepSeekV4Graph generic(cfg);
    EXPECT_FALSE(generic.validateCoreActivationRoots(live));
    EXPECT_TRUE(generic.validateCoreActivationRoots([](BufferId id) {
        return id != BufferId::Q_PROJ && id != BufferId::ATTN_OUTPUT;
    }));
}

/** @test Accept odd and maximum complete group partitions, not a degree whitelist. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDADomainRetainsOriginalDomainAtEachValidWidth)
{
    const auto model = deepSeekV4Metadata();
    const auto &geometry = *deepseek4::memoryGeometry(model.memoryProfile());
    const int maximum = DeepSeekV4TensorParallelGeometry::maximumParticipants(geometry);
    for (int width = 2; width <= maximum; ++width)
    {
        auto placement = denseDeepSeekPlacement(width);
        const auto bound = deepseek4::DenseCUDADomain::bind(placement, geometry);
        EXPECT_EQ(&bound.domain(), &placement.domains.front());
        EXPECT_EQ(bound.domain().participants.size(), static_cast<std::size_t>(width));
    }
    auto oversized = denseDeepSeekPlacement(maximum + 1);
    EXPECT_THROW((void)deepseek4::DenseCUDADomain::bind(oversized, geometry), std::invalid_argument);
}

/** @test No foreign rank, mixed backend, duplicate, or changed expert policy can satisfy this domain role. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDADomainRejectsForeignPhysicalAndExpertRoles)
{
    const auto model = deepSeekV4Metadata();
    const auto &geometry = *deepseek4::memoryGeometry(model.memoryProfile());
    const auto check = [&](auto mutate) {
        auto candidate = denseDeepSeekPlacement(3);
        mutate(candidate.domains.front());
        EXPECT_THROW((void)deepseek4::DenseCUDADomain::bind(candidate, geometry), std::invalid_argument);
    };
    check([](auto &domain) { domain.world_ranks.back()++; });
    check([](auto &domain) { domain.participants.back().numa_node = -1; });
    check([](auto &domain) { domain.participants.back().numa_node++; });
    check([](auto &domain) { domain.participants.back() = domain.participants.front(); });
    check([](auto &domain) { domain.backend = CollectiveBackendType::RCCL; });
    check([](auto &domain) { domain.routed_compute_policy = RoutedExpertComputePolicy::Replicated; });
    check([](auto &domain) { domain.routed_compute_policy = RoutedExpertComputePolicy::GateUpOwnedDownColumns; });
    check([](auto &domain) { domain.weights = {1.f, 2.f, 1.f}; });
}

/** @test CPU service has its own sharded packet; it never becomes a dense member or a colocated ticket. */
TEST(DeepSeekV4TopologyAdmission, MappedShardServiceRetainsBothOriginalDomains)
{
    const auto model = deepSeekV4Metadata();
    const auto &geometry = *deepseek4::memoryGeometry(model.memoryProfile());
    auto plan = denseDeepSeekPlacement(2);
    EXPECT_FALSE(deepseek4::requiresExactMappedWidths(nullptr));
    EXPECT_FALSE(deepseek4::requiresExactMappedWidths(&plan));
    plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
    plan.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
    plan.routed_tiers.emplace_back().domain = "capacity";
    auto &service = plan.domains.emplace_back();
    service.name = "capacity";
    service.scope = ExecutionDomainScope::NODE_LOCAL;
    service.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
    service.participants = {GlobalDeviceAddress::cpu(7, "node"), GlobalDeviceAddress::cpu(8, "node")};
    service.world_ranks = {3, 4};
    std::swap(plan.domains.front(), plan.domains.back());
    const auto bound = deepseek4::DenseCUDADomain::bind(plan, geometry);
    EXPECT_EQ(&bound.domain(), &plan.domains.back());
    EXPECT_EQ(bound.mappedService(), &plan.domains.front());
    ASSERT_TRUE(deepseek4::requiresExactMappedWidths(&plan));
    // Never exchange stale original route slots from an earlier large call.
    for (const int width : {63, 512, 4096})
    {
        const auto family = exactPrefillGraphWidths(width);
        for (const int rows : {32768, 0, 1, 257, 3, 4095, 65, 4097, 17})
        {
            auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(
                family, 15, rows, PrefillChunkWidthPolicy::ExactRetained);
            const auto schedule = planPrefillChunkSchedule(policy);
            ASSERT_TRUE(schedule.ok) << schedule.error;
            EXPECT_FALSE(devicePrefillCursorScheduleMismatch(schedule, policy));
            int cursor = 15;
            for (const auto &chunk : schedule.chunks)
            {
                EXPECT_EQ(chunk.token_offset, cursor);
                EXPECT_EQ(chunk.real_count, chunk.bucket_seq_len);
                cursor += chunk.real_count;
            }
            EXPECT_EQ(cursor, rows + 15);
            policy.bucket_sizes.erase(policy.bucket_sizes.begin());
            EXPECT_FALSE(planPrefillChunkSchedule(policy).ok);
        }
    }
    // Speculation names this shape only when each CPU shard has its own rank.
    using Shape = deepseek4::SpeculativePlacement;
    const auto shape = [](const MoERoutedExpertPlacementPlan &candidate, int worldSize) {
        OrchestrationConfig config;
        config.moe_routed_expert_plan = std::make_shared<MoERoutedExpertPlacementPlan>(candidate);
        return deepseek4::speculativePlacement(config, worldSize);
    };
    EXPECT_EQ(shape(plan, 2), Shape::CUDATensorParallelWithCPUExperts);
    EXPECT_EQ(shape(plan, 1), Shape::Unsupported);
    EXPECT_EQ(shape(plan, 3), Shape::Unsupported);
    EXPECT_EQ(shape(denseDeepSeekPlacement(2), 1), Shape::LocalCUDATensorParallel);
    EXPECT_EQ(shape(denseDeepSeekPlacement(2), 2), Shape::Unsupported);
    for (int fault = 0; fault < 4; ++fault)
    {
        auto wrong = plan;
        auto &cpu = wrong.domains.front();
        if (fault == 0) cpu.participants.pop_back();
        if (fault == 1) cpu.participants.back() = GlobalDeviceAddress::cuda(1);
        if (fault == 2) cpu.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        if (fault == 3) wrong.continuation_domain = cpu.name;
        EXPECT_EQ(shape(wrong, 2), Shape::Unsupported) << fault;
    }
    const auto ordinary = deepseek4::OrdinaryResidentRequest::from(1, MTPRuntimeConfig{});
    ASSERT_TRUE(ordinary);
    for (int rank : {3, 4})
        EXPECT_FALSE(ordinary->hostedTopology(plan, rank, 5, MoEExpertTransferMode::SparseTokenRows));
    EXPECT_THROW((void)ordinary->hostedTopology(plan, 3, 4, MoEExpertTransferMode::SparseTokenRows), std::invalid_argument);
    EXPECT_THROW((void)ordinary->hostedTopology(plan, 3, 5, MoEExpertTransferMode::DenseFullSequence), std::invalid_argument);
    const auto reject = [&](auto mutate) {
        auto invalid = plan;
        mutate(invalid.domains.front());
        EXPECT_THROW((void)deepseek4::DenseCUDADomain::bind(invalid, geometry), std::invalid_argument);
    };
    reject([](auto &cpu) { cpu.participants.pop_back(); cpu.world_ranks.pop_back(); });
    reject([](auto &cpu) { cpu.participants.back() = cpu.participants.front(); });
    reject([](auto &cpu) { cpu.participants.back() = GlobalDeviceAddress::cpu(8, "foreign"); });
    reject([](auto &cpu) { cpu.world_ranks.back() = -1; });
    reject([](auto &cpu) { cpu.scope = ExecutionDomainScope::RANK_LOCAL; });
    reject([](auto &cpu) { cpu.routed_compute_policy = RoutedExpertComputePolicy::Apportioned; });
}

/** @test The original CPU serial envelope must authenticate every published tail, including an odd common maximum. */
TEST(DeepSeekV4TopologyAdmission, MappedCPUEnvelopeOwnsExactRetainedWidths)
{
    const auto inventory = exactPrefillGraphWidths(4096);
    for (const auto family : {CPUSerialExpertFamilyPolicy::PublishedSchedule, CPUSerialExpertFamilyPolicy::LocalPowerOfTwo})
    {
        const CPUSerialExpertStorageEnvelope cpu(DeviceId::cpu(), 4096, 1, 4096, 6, inventory, 1,
            inventory.size(), true, family, 1024, 256);
        for (const int width : {4096, 4095, 65, 17, 3, 1})
        {
            auto retained = exactPrefillGraphWidths(width);
            EXPECT_LE(cpu.project(width, 1, retained)->physicalBytes(), cpu.admitted()->physicalBytes());
            retained.erase(retained.begin());
            EXPECT_THROW((void)cpu.project(width, 1, retained), std::invalid_argument);
        }
    }
}

/** @test The production capability gate accepts native full-depth TP with FP32 collectives, with or without --mmproj. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDAValidatorRequiresOriginalDomain)
{
    const DeepSeekV4DirectoryModel model;
    auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(denseDeepSeekPlacement(3));
    OrchestrationConfig config;
    config.moe_routed_expert_plan = plan;
    config.mtp.enabled = false;
    config.tp_allreduce_precision_override = "fp32";
    const auto admitted = TPPPValidator::validate(config, model);
    EXPECT_TRUE(admitted.valid) << admitted.toString();
    config.tp_allreduce_precision_override = "fp16";
    EXPECT_FALSE(TPPPValidator::validate(config, model).valid);
    config.tp_allreduce_precision_override = "fp32";
    // Image publication is sealed later from the actual roster; the capability
    // gate no longer rejects the tower itself.
    config.mmproj_path = "not-loaded.gguf";
    EXPECT_TRUE(TPPPValidator::validate(config, model).valid);
    config.mmproj_path.clear();
    config.batch_size = 2;
    EXPECT_FALSE(TPPPValidator::validate(config, model).valid);
}

/** @test Full prefill prices separate HC cuts and endpoints; fixed decode adds no HC handle. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDAArrivalQuoteCountsOnlyItsOriginalWorkDefinitions)
{
    using Phase = deepseek4::CUDAArrivalPhase;
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::FixedDecodePosition, 43, 21, true), 0u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::FixedDecodePosition, 1, 1, false), 0u);
    EXPECT_EQ(deepseek4::residentCUDAArrivalSites(Phase::FixedDecodePosition, 43, 21), 43u);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::FixedDecodePosition, 1, 2, false), std::invalid_argument);
    // A selected layer and a window layer have the same two compute handles.
    for (auto selected : {0u, 21u, 43u})
        EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 43, selected, true), 88u);
    constexpr auto mapped = deepseek4::CUDARouteTransfer::MappedCohort;
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 43, 21, true, mapped), 131u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::FixedDecodePosition, 43, 21, true, mapped), 0u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 6, 2, true), 14u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 1, 0, false), 3u);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, (max - 1) / 2, 0, false), max);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, (max - 1) / 2, 0, true),
        std::overflow_error);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, max / 3, 0, true, mapped),
        std::overflow_error);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 0, 0, true), std::invalid_argument);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 3, 4, true), std::invalid_argument);
}

/** @test The real source/rank compiler publishes balanced Q groups and exact shared K intervals together. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDARankPlanSealsOriginalAttentionAndSharedExpertIntervals)
{
    const auto directory = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);
    ExecutionPlanBuilder builder;
    for (const int width : {2, 3})
    {
        SCOPED_TRACE(width);
        const auto cluster = inventory(1, width);
        std::string tier = "main=cuda:0";
        for (int ordinal = 1; ordinal < width; ++ordinal) tier += ",cuda:" + std::to_string(ordinal);
        tier += ";priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded";
        const auto config = parse({"--no-mtp", "--expert-tier", tier,
            "--moe-continuation-dense-policy", "tensor-parallel", "--tp-allreduce-precision", "fp32",
            "--moe-residency-maintenance", "off"});
        const auto resolved = ResolvedRankOrchestration::resolve(config, model, cluster, builder, 0);
        const auto &rank = resolved.rankPlan();
        const auto &assignment = rank.runtime.retained_local_tp_assignment;
        ASSERT_TRUE(assignment);
        ASSERT_EQ(assignment->worldSize(), width);
        const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(model.memoryProfile()), width);
        int sharedEnd = 0;
        for (const auto &member : assignment->assignments())
        {
            EXPECT_NO_THROW((void)geometry.shardForAssignment(member));
            EXPECT_EQ(member.device, rank.local_tp_devices.at(member.local_rank).toLocalDeviceId());
            EXPECT_EQ(member.kv_head_count, 1);
            EXPECT_EQ(member.d_ff_start, sharedEnd);
            EXPECT_GT(member.d_ff_count, 0);
            sharedEnd = member.dFFEnd();
        }
        EXPECT_EQ(sharedEnd, 384);
    }
}

/**
 * @test `--mmproj` alone seals rooted image publication on every original
 * member, rooted at the effective primary device; text TP seals none, and a
 * text-only checkpoint cannot be given a tower.
 */
TEST(DeepSeekV4TopologyAdmission, DenseCUDARankPlanSealsImagePublicationOnlyFromMMProj)
{
    auto directory = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
    const PlanningModelMetadata text(ModelMemoryProfile::fromGGUF(directory), 3);
    for (std::size_t layer = 0; layer < directory.block_count; ++layer)
        directory.tensors.push_back({.name = "blk." + std::to_string(layer) + ".exp_probs_b_vl.bias",
            .dimensions = {4}, .type = GGUFTensorType::F32, .offset = 0, .size_bytes = 16, .split_idx = 0});
    const PlanningModelMetadata vision(ModelMemoryProfile::fromGGUF(directory), 3);
    ASSERT_GT(vision.memoryProfile().imageBankRows(), 0u);
    ExecutionPlanBuilder builder;
    for (const int width : {2, 3})
    {
        SCOPED_TRACE(width);
        const auto cluster = inventory(1, width);
        std::string tier = "main=cuda:0";
        for (int ordinal = 1; ordinal < width; ++ordinal) tier += ",cuda:" + std::to_string(ordinal);
        tier += ";priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded";
        std::vector<std::string> arguments{"--no-mtp", "--expert-tier", tier,
            "--moe-continuation-dense-policy", "tensor-parallel", "--tp-allreduce-precision", "fp32",
            "--moe-residency-maintenance", "off"};
        const auto plain = ResolvedRankOrchestration::resolve(parse(arguments), vision, cluster, builder, 0);
        EXPECT_EQ(plain.rankPlan().runtime.retained_local_tp_assignment->promptEmbeddingPublication(),
                  PromptEmbeddingPeerPublication::None) << "a vision checkpoint alone admits no image roots";
        arguments.insert(arguments.end(), {"--mmproj", "projector.gguf"});
        const auto images = ResolvedRankOrchestration::resolve(parse(arguments), vision, cluster, builder, 0);
        const auto &rank = images.rankPlan();
        const auto &assignment = *rank.runtime.retained_local_tp_assignment;
        EXPECT_EQ(assignment.promptEmbeddingPublication(), PromptEmbeddingPeerPublication::RootedBroadcast);
        EXPECT_EQ(rank.primary_device, rank.local_tp_devices.front()) << "the tower is charged on the root member";
        EXPECT_EQ(assignment.forRank(0).device, rank.primary_device.toLocalDeviceId());
        for (const auto &member : assignment.assignments())
            EXPECT_EQ(member.prompt_embedding_publication, PromptEmbeddingPeerPublication::RootedBroadcast);
        EXPECT_THROW((void)ResolvedRankOrchestration::resolve(parse(arguments), text, cluster, builder, 0),
                     std::invalid_argument);
    }
}

/** @test A 307-row request ends in a counted M1 publication, not a serial decode or verifier replay. */
TEST(DeepSeekV4TopologyAdmission, MappedPostRouterRequiresOriginalPhaseAndRowMode)
{
    using Phase = MoEOverlayServicePhaseHint;
    using Mode = MoEIntermediateShardRowMode;
    using deepseek4::matchesMappedPostRouter;
    MoEIntermediateShardPipelineParams shard{};
    MoERoutingStage::Params router{};
    for (const int width : {256, 32, 16, 2, 1})
    {
        SCOPED_TRACE(width);
        router.seq_len = shard.rows = width;
        shard.phase = Phase::Prefill;
        shard.row_mode = Mode::Grouped;
        router.force_grouped_verifier_prefill_for_decode = width == 1;
        ASSERT_TRUE(matchesMappedPostRouter(Phase::Prefill, width, shard, router));
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Decode, width, shard, router));
        router.force_decode_equivalent_verifier_prefill = true;
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, width, shard, router));
        router.force_decode_equivalent_verifier_prefill = false;
        router.force_grouped_verifier_prefill_for_decode = width != 1;
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, width, shard, router));
        shard.row_mode = Mode::Decode;
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, width, shard, router));
    }
    router.seq_len = shard.rows = 1;
    router.force_grouped_verifier_prefill_for_decode = false;
    shard.row_mode = Mode::Decode;
    shard.phase = Phase::Decode;
    ASSERT_TRUE(matchesMappedPostRouter(Phase::Decode, 1, shard, router));
    EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, 1, shard, router));
    router.force_grouped_verifier_prefill_for_decode = true;
    EXPECT_FALSE(matchesMappedPostRouter(Phase::Decode, 1, shard, router));
    router.force_grouped_verifier_prefill_for_decode = false;
    shard.row_mode = Mode::Grouped;
    EXPECT_FALSE(matchesMappedPostRouter(Phase::Decode, 1, shard, router));
    shard.phase = Phase::GroupedVerifier;
    EXPECT_FALSE(matchesMappedPostRouter(Phase::GroupedVerifier, 1, shard, router));
    // Speculative target rows are grouped and use decode arithmetic at every width, one included.
    router.force_decode_equivalent_verifier_prefill = true;
    for (const int width : {1, 2, 8})
    {
        router.seq_len = shard.rows = width;
        router.force_grouped_verifier_prefill_for_decode = width == 1;
        EXPECT_TRUE(matchesMappedPostRouter(Phase::GroupedVerifier, width, shard, router));
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, width, shard, router));
        EXPECT_FALSE(matchesMappedPostRouter(Phase::Decode, width, shard, router));
        router.force_grouped_verifier_prefill_for_decode = width != 1;
        EXPECT_FALSE(matchesMappedPostRouter(Phase::GroupedVerifier, width, shard, router));
    }
    router.force_decode_equivalent_verifier_prefill = false;
    router.seq_len = shard.rows = 1;
    shard.phase = Phase::Prefill;
    router.force_grouped_verifier_prefill_for_decode = true;
    shard.rows = 2;
    EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, 1, shard, router));
    shard.rows = 1;
    router.seq_len = 2;
    EXPECT_FALSE(matchesMappedPostRouter(Phase::Prefill, 1, shard, router));
}

/** @test F-fragment and complete-expert routers bind the very same original score/hash policy. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDAFragmentRouterKeepsOriginalHashAndScore)
{
    const auto directory = test::deepSeekV4MetadataFixture();
    const DeepSeekV4Config model(directory);
    INT32Tensor hash({32u, 2u});
    FP32Tensor bias({4u});
    LayerWeights weights;
    DeepSeekV4LayerWeights<TensorBase *> dsv4_weights;
    dsv4_weights.hash_table = &hash;
    dsv4_weights.router_bias = &bias;
    deepseek4::setLayerWeights(weights, std::move(dsv4_weights));
    const std::int32_t recordedToken = 7; // Address identity only; no GPU dereference in the contract test.
    ForwardInput input{};
    input.token_ids_device = &recordedToken;
    MoERoutingStage::Params hashRoute{};
    hashRoute.device_id = DeviceId::cuda(4);
    deepseek4::bindRouterDeclaration(hashRoute, model, 0, weights, input, true);
    EXPECT_EQ(hashRoute.scoring_function, MoERouterScoringPolicy::Function::SqrtSoftplus);
    EXPECT_EQ(hashRoute.scoring_route_scale, model.routeScale());
    EXPECT_EQ(hashRoute.scoring_hash_table, &hash);
    EXPECT_EQ(hashRoute.scoring_token_ids, &recordedToken);
    EXPECT_EQ(hashRoute.scoring_image_bias, nullptr);
    MoERoutingStage::Params scoreRoute{};
    scoreRoute.device_id = DeviceId::cuda(4);
    deepseek4::bindRouterDeclaration(scoreRoute, model, 1, weights, input, true);
    EXPECT_EQ(scoreRoute.scoring_function, hashRoute.scoring_function);
    EXPECT_EQ(scoreRoute.scoring_route_scale, hashRoute.scoring_route_scale);
    EXPECT_EQ(scoreRoute.scoring_selection_bias, &bias);
    EXPECT_EQ(scoreRoute.scoring_hash_table, nullptr);
    input.token_ids_device = nullptr;
    EXPECT_THROW(deepseek4::bindRouterDeclaration(hashRoute, model, 0, weights, input, true), std::invalid_argument);
}

/** @test DenseCPUDomain binds valid multi-rank CPU TP domains (TensorSharded & Apportioned) and rejects invalid ones. */
TEST(DeepSeekV4TopologyAdmission, DenseCPUDomainAdmitsMultiRankAndRejectsForeignRoles)
{
    const auto geometry = DeepSeekV4MemoryGeometry::fromConfig(DeepSeekV4Config(test::deepSeekV4MetadataFixture(
        512, {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384})));
    const auto makeCPUPlan = [](int ranks, ExecutionDomainScope scope, CollectiveBackendType backend,
                                RoutedExpertComputePolicy compute) {
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        plan.continuation_domain = plan.base_model_domain = plan.shared_expert_domain = "main";
        plan.continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
        RoutedExpertDomain domain;
        domain.name = "main";
        domain.scope = scope;
        domain.backend = backend;
        domain.routed_compute_policy = compute;
        domain.routed_phase_policy = RoutedExpertPhasePolicy::Uniform;
        domain.routed_decode_assignment_policy = RoutedExpertAssignmentPolicy::StaticOwner;
        domain.routed_prefill_assignment_policy = RoutedExpertAssignmentPolicy::StaticOwner;
        for (int r = 0; r < ranks; ++r)
        {
            domain.participants.push_back(GlobalDeviceAddress::cpu(0, "node-" + std::to_string(r)));
            domain.world_ranks.push_back(r);
        }
        plan.domains.push_back(std::move(domain));
        plan.routed_tiers.push_back({.name = "main", .domain = "main", .priority = 0});
        return plan;
    };

    for (const int width : {2, 3, 4})
    {
        for (const auto compute : {RoutedExpertComputePolicy::TensorSharded, RoutedExpertComputePolicy::Apportioned})
        {
            const auto plan = makeCPUPlan(width, ExecutionDomainScope::GLOBAL, CollectiveBackendType::MPI, compute);
            const auto bound = deepseek4::DenseCPUDomain::bind(plan, geometry);
            EXPECT_EQ(bound.domain().participants.size(), static_cast<std::size_t>(width));
            const auto unified = deepseek4::DenseDomain::bind(plan, geometry);
            EXPECT_TRUE(unified.isCPU());
            EXPECT_FALSE(unified.isCUDA());
        }
    }
    // Width > o_groups (4) rejected.
    {
        const auto oversized = makeCPUPlan(5, ExecutionDomainScope::GLOBAL, CollectiveBackendType::MPI, RoutedExpertComputePolicy::Apportioned);
        EXPECT_THROW((void)deepseek4::DenseCPUDomain::bind(oversized, geometry), std::invalid_argument);
    }
    // NCCL backend rejected on CPU.
    {
        const auto nccl_cpu = makeCPUPlan(2, ExecutionDomainScope::GLOBAL, CollectiveBackendType::NCCL, RoutedExpertComputePolicy::TensorSharded);
        EXPECT_THROW((void)deepseek4::DenseCPUDomain::bind(nccl_cpu, geometry), std::invalid_argument);
    }
    // Duplicate world ranks rejected.
    {
        auto dup = makeCPUPlan(2, ExecutionDomainScope::GLOBAL, CollectiveBackendType::MPI, RoutedExpertComputePolicy::Apportioned);
        dup.domains.front().world_ranks[1] = 0;
        EXPECT_THROW((void)deepseek4::DenseCPUDomain::bind(dup, geometry), std::invalid_argument);
    }
    // RANK_LOCAL rejected for CPU dense TP.
    {
        const auto rank_local = makeCPUPlan(2, ExecutionDomainScope::RANK_LOCAL, CollectiveBackendType::MPI, RoutedExpertComputePolicy::Apportioned);
        EXPECT_THROW((void)deepseek4::DenseCPUDomain::bind(rank_local, geometry), std::invalid_argument);
    }
}

/** @test Automatic search discovers multi-node pure-CPU ExpertOverlay without polluting single-node CPU search. */
TEST(DeepSeekV4TopologyAdmission, AutomaticMultiNodePureCPUExpertOverlayDiscovery)
{
    const auto directory = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);

    // 1. Single-node dual-socket CPU: no CPU->CPU ExpertOverlay emitted (NODE_LOCAL TP owns it).
    {
        const auto single_node = inventory(2, 0); // Both ranks share node_id = 0.
        auto req = parse({"--no-mtp"});
        req.automatic_planning.only_backends = std::vector{DeviceType::CPU};
        req.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::ExpertOverlay};
        int count = 0;
        visitAutomaticOrchestrationCandidates(req, model, single_node, [&](auto) { ++count; });
        EXPECT_EQ(count, 0);
    }

    // 2. 4-node CPU cluster: discovers pure-CPU ExpertOverlay with 1 continuation node + 3 remote expert nodes.
    {
        ClusterInventory quad;
        quad.world_size = 4;
        for (int r = 0; r < 4; ++r)
        {
            RankInventory entry;
            entry.rank = r;
            entry.local_rank = 0;
            entry.node_id = r;
            entry.hostname = "cpu-node-" + std::to_string(r);
            entry.numa_nodes = 1;
            entry.cpu.numa_node = 0;
            entry.cpu_cores = 4;
            entry.cpu_worker_threads = 4;
            quad.ranks.push_back(std::move(entry));
        }
        quad.buildNodeAggregations();

        auto req = parse({"--no-mtp"});
        req.automatic_planning.only_backends = std::vector{DeviceType::CPU};
        req.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::ExpertOverlay};
        bool found_1_plus_3 = false;
        visitAutomaticOrchestrationCandidates(req, model, quad, [&](auto candidate) {
            ASSERT_TRUE(candidate.config.moe_routed_expert_plan);
            const auto &plan = *candidate.config.moe_routed_expert_plan;
            ASSERT_EQ(plan.domains.size(), 2u);
            EXPECT_EQ(plan.domains[0].participants.size(), 1u);
            EXPECT_TRUE(plan.domains[0].participants[0].isCPU());
            if (plan.domains[1].participants.size() == 3u)
                found_1_plus_3 = true;
        });
        EXPECT_TRUE(found_1_plus_3);
    }
}

/** @test CPU Global TP FFN builders (TensorSharded & Apportioned) must dispatch residual-trunk HC and router hooks for DeepSeek-V4. */
TEST(DeepSeekV4TopologyAdmission, CPUFShardAndApportionedFFNBuildersHonorResidualTrunkAndRouterHooks)
{
    const std::filesystem::path rel = std::filesystem::path("src") / "v2" / "models" / "common" / "MoERoutedFFNService.cpp";
    std::filesystem::path path;
#ifdef LLAMINAR_REPO_ROOT
    path = std::filesystem::path(LLAMINAR_REPO_ROOT) / rel;
#endif
    if (path.empty() || !std::filesystem::exists(path))
    {
        for (const auto &seed : {std::filesystem::current_path(), std::filesystem::path(__FILE__).parent_path()})
        {
            std::filesystem::path cur = seed;
            for (int depth = 0; depth < 12 && !cur.empty(); ++depth)
            {
                if (std::filesystem::exists(cur / rel))
                {
                    path = cur / rel;
                    break;
                }
                const auto parent = cur.parent_path();
                if (parent == cur)
                    break;
                cur = parent;
            }
            if (!path.empty() && std::filesystem::exists(path))
                break;
        }
    }
    std::ifstream in(path);
    ASSERT_TRUE(in.is_open()) << "Unable to open " << path;
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    const std::size_t fshard_pos =
        src.find("ComputeGraph MoERoutedFFNService::buildCPUIntermediateShardFFNGraphForLayer(");
    const std::size_t app_pos =
        src.find("ComputeGraph MoERoutedFFNService::buildCPUApportionedGlobalTPFFNGraphForLayer(");
    ASSERT_NE(fshard_pos, std::string::npos);
    ASSERT_NE(app_pos, std::string::npos);
    ASSERT_LT(fshard_pos, app_pos);

    const std::size_t app_end = src.find("\n    void MoERoutedFFNService::", app_pos);
    const std::string fshard_body = src.substr(fshard_pos, app_pos - fshard_pos);
    const std::string app_body = app_end == std::string::npos
                                     ? src.substr(app_pos)
                                     : src.substr(app_pos, app_end - app_pos);

    for (const auto &[name, body] : std::array<std::pair<const char *, const std::string &>, 2>{
             {{"TensorSharded", fshard_body}, {"Apportioned", app_body}}})
    {
        SCOPED_TRACE(name);
        EXPECT_NE(body.find("core_.config().usesResidualTrunk()"), std::string::npos)
            << "Must check usesResidualTrunk() rather than flash_next so DeepSeek-V4 HC trunk runs";
        EXPECT_EQ(body.find("core_.config().flash_next"), std::string::npos)
            << "Must not gate residual-trunk behavior on flash_next alone";
        EXPECT_NE(body.find("policy_.configure_router"), std::string::npos)
            << "Must invoke policy_.configure_router for DeepSeek-V4 sqrt-softplus/hash routing";
        EXPECT_NE(body.find("policy_.on_ffn_sum_node"), std::string::npos)
            << "Must invoke policy_.on_ffn_sum_node before HC block write";
        EXPECT_NE(body.find("policy_.routed_swiglu_activation"), std::string::npos);
        EXPECT_NE(body.find("policy_.shared_swiglu_activation"), std::string::npos);
    }
}


