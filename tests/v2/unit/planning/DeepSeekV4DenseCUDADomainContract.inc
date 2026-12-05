/**
 * @file DeepSeekV4DenseCUDADomainContract.inc
 * @brief Device-free ownership boundary checks for the native DeepSeek-V4 continuation.
 *
 * The topology fixture names observed endpoints but never loads a GPU backend.
 * Physical source geometry limits participant counts; a successful two-member
 * fixture does not establish a fixed-width cohort requirement.
 */
#include "models/deepseek4/DeepSeekV4DenseCUDADomain.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "models/deepseek4/DeepSeekV4RouterDeclaration.h"
#include "../models/deepseek4/DeepSeekV4MetadataFixture.h"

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

/** @test Accept odd and maximum complete group partitions, not a degree whitelist. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDADomainRetainsOriginalDomainAtEachValidWidth)
{
    const auto model = deepSeekV4Metadata();
    const auto &geometry = *model.memoryProfile().deepseek_v4;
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
    const auto &geometry = *model.memoryProfile().deepseek_v4;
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
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::FixedDecodePosition, 43, 21, true, true), 43u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 43, 21, true, true), 196u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 6, 2, true, true), 29u);
    EXPECT_EQ(deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 1, 0, false, false), 5u);
    EXPECT_THROW((void)deepseek4::denseTPCUDAArrivalSites(Phase::CountedPrefill, 3, 4, true, false), std::invalid_argument);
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
        const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*model.memoryProfile().deepseek_v4, width);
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
    ASSERT_GT(vision.memoryProfile().deepseek_v4->image_bank_rows, 0u);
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

/** @test F-fragment and complete-expert routers bind the very same original score/hash policy. */
TEST(DeepSeekV4TopologyAdmission, DenseCUDAFragmentRouterKeepsOriginalHashAndScore)
{
    const auto directory = test::deepSeekV4MetadataFixture();
    const DeepSeekV4Config model(directory);
    INT32Tensor hash({32u, 2u});
    FP32Tensor bias({4u});
    LayerWeights weights;
    weights.deepseek_v4.hash_table = &hash;
    weights.deepseek_v4.router_bias = &bias;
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
