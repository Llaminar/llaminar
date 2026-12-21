/**
 * @file DeepSeekV4AutomaticTPContract.inc
 * @brief Device-free candidate, source geometry, PMA and ranking checks for issue #100.
 * Included in the registered DeepSeekV4TopologyAdmission preflight suite.
 */
#include "planning/AutomaticOrchestrationPlanner.h"
#include "planning/PlanningForwardStateWork.h"
#include "planning/WeightMemoryEstimator.h"
#include <array>
#include "../../utils/DeepSeekV4TensorParallelFixture.h"
#include "../../utils/PlanningHostServiceFixture.h"
#include "fixtures/backends/NativeGraphObjectGeometryRecordedAccess.h"

/** @test The visitor never receives a pool the original whole-group domain cannot bind. */
TEST(DeepSeekV4TopologyAdmission, AutomaticDenseCUDAFiltersBeforeEvaluation)
{
    const auto directory = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);
    auto observed = inventory(2, 6);
    // Visible but remote from the original owner. Neither its ordinal nor a
    // CPU-only follower may complete a TP candidate on the first rank.
    observed.ranks.front().gpus.back().numa_node = 4;
    auto request = parse({"--no-mtp", "--moe-residency-maintenance", "off"});
    request.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::TensorParallel};
    std::array<int, 5> widths{};
    visitAutomaticOrchestrationCandidates(request, model, observed, [&](auto candidate) {
        ASSERT_TRUE(candidate.config.moe_routed_expert_plan);
        const auto &plan = *candidate.config.moe_routed_expert_plan;
        const auto bound = deepseek4::DenseCUDADomain::bind(plan, *model.memoryProfile().deepseek_v4);
        ASSERT_EQ(candidate.membership.discoveryRanks(), std::vector<int>{0});
        const auto &domain = bound.domain();
        ASSERT_LT(domain.participants.size(), widths.size());
        ++widths[domain.participants.size()];
        for (const auto &member : domain.participants) EXPECT_LT(member.device_ordinal, 5);
        ExecutionPlanBuilder builder;
        const auto resolved = ResolvedRankOrchestration::resolve(candidate.config, model,
            candidate.membership.inventory(), builder, 0);
        const auto &assignment = resolved.rankPlan().runtime.retained_local_tp_assignment;
        ASSERT_TRUE(assignment);
        if (assignment->worldSize() == 3)
        {
            EXPECT_EQ(assignment->forRank(0).head_count, 4);
            EXPECT_EQ(assignment->forRank(1).head_count, 2);
            EXPECT_EQ(assignment->forRank(2).head_count, 2);
        }
    });
    EXPECT_EQ(widths, (std::array<int, 5>{0, 0, 10, 10, 5}));
    // A native Q8_0 output-B has 32-element blocks. Two 16-wide groups
    // per participant fit, but the 2/1/1 and 1/1/1/1 group cuts do not.
    auto blocked = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 16, .expert_intermediate = 384});
    auto *output = blocked.findTensor("blk.1.attn_output_b.weight");
    ASSERT_NE(output, nullptr);
    output->type = GGUFTensorType::Q8_0;
    output->size_bytes = output->dimensions[0] * output->dimensions[1] / output->getBlockSize() * output->getTypeSize();
    const PlanningModelMetadata encoded(ModelMemoryProfile::fromGGUF(blocked), 3);
    int pairs = 0;
    visitAutomaticOrchestrationCandidates(request, encoded, observed, [&](auto candidate) {
        EXPECT_EQ(continuationParticipants(candidate.config), 2u);
        ++pairs;
    });
    EXPECT_EQ(pairs, 10);
    const auto none = [](auto) { FAIL() << "an inadmissible pool reached evaluation"; };
    request.batch_size = 2;
    visitAutomaticOrchestrationCandidates(request, model, observed, none);
    request.batch_size = 1;
    request.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
    visitAutomaticOrchestrationCandidates(request, model, observed, none);
}

/** @test The discovery process cannot substitute its local card for the observed member. */
TEST(DeepSeekV4TopologyAdmission, AutomaticDenseCUDAQuotesOriginalArchitecture)
{
    const auto model = deepSeekV4Metadata();
    const auto device = DeviceId::cuda(17);
    auto policy = PlanningWeightSourcePolicy::current();
    policy.observed_cuda = ObservedCUDAArchitecture{device, 9, 0};
    policy.deepseek_v4_family = deepseek4::CountedRoutedArithmetic::GroupedBF16;
    if (deepseek4::kDeepSeekV4HopperSplitCompiled)
        EXPECT_EQ(policy.sharedArithmetic(device, model.memoryProfile()), deepseek4::SharedArithmetic::HopperFP8K128V2);
    else
        EXPECT_THROW(policy.sharedArithmetic(device, model.memoryProfile()), std::invalid_argument);
    EXPECT_THROW(policy.sharedArithmetic(DeviceId::cuda(0), model.memoryProfile()), std::invalid_argument);
    policy.observed_cuda = ObservedCUDAArchitecture{device, 8, 6};
    EXPECT_THROW(policy.sharedArithmetic(device, model.memoryProfile()), std::invalid_argument);
    policy.deepseek_v4_family = deepseek4::CountedRoutedArithmetic::ExactQ8;
    EXPECT_EQ(policy.sharedArithmetic(device, model.memoryProfile()), deepseek4::SharedArithmetic::Original);
}

#ifdef HAVE_CUDA
/** @test Actual PMA admission precedes each synthetic latency estimate. Changing only
 * the evidence must let each competing placement win. Never start a CUDA worker. */
TEST(DeepSeekV4TopologyAdmission, AutomaticDenseCUDACompetesAndMatchesAuthoredPlan)
{
    using Strategy = OrchestrationStrategy;
    test::DeepSeekV4TensorParallelFile file({.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384}, {});
    PlanningModelSource source(file.path());
    auto observed = inventory(1, 2);
    auto &rank = observed.ranks.front();
    rank.cpu.memory_bytes = rank.cpu.free_memory_bytes = 64ull << 30;
    rank.cpu.compute_units = rank.cpu_cores;
    for (auto &card : rank.gpus)
    {
        card.memory_bytes = card.free_memory_bytes = 32ull << 30;
        card.compute_capability_major = 8;
        card.compute_capability_minor = 6;
    }
    observed.buildNodeAggregations();
    const OrchestrationCandidateMemoryPolicy memory{.prefill_bucket_rows = {32, 64},
        .minimum_prefill_sequence_rows = 1, .maximum_cached_prefill_buckets = 8,
        .retained_host_services = test::planningHostServiceBudgets(1),
        .native_graph_objects = test::NativeGraphObjectGeometryRecordedAccess::uniform()};
    const std::vector<std::string> common{"-m", file.path(), "--no-mtp", "-c", "512", "--moe-residency-maintenance", "off"};
    auto arguments = common;
    // Compare explicit apply documents, not the parser's pre-resolution InferFromPlacement intent.
    arguments.insert(arguments.end(), {"--planning-mode", "apply", "--expert-tier",
        "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded",
        "--moe-continuation-dense-policy", "tensor-parallel"});
    const auto authored = AdmittedOrchestrationCandidate::admit(
        {Strategy::TensorParallel, ExecutionRankMembership(observed, {0}), parse(arguments)}, source, memory);
    const auto request = parse(common);
    for (const auto best : {Strategy::TensorParallel, Strategy::SingleDevice, Strategy::ExpertOverlay})
    {
        SCOPED_TRACE(static_cast<int>(best));
        const auto selected = AutomaticOrchestrationPlanner::select(request, source, observed, memory, {32, 64},
            [&](const AdmittedOrchestrationCandidate &candidate, const auto &work) {
                EXPECT_TRUE(candidate.physicalAdmission().plan().fits());
                if (candidate.strategy() == Strategy::TensorParallel)
                {
                    EXPECT_TRUE(candidate.overlayCapacity());
                    for (const auto &device : candidate.devicePlans())
                    for (const auto phase : {PlanningMainForwardPhase::Prefill, PlanningMainForwardPhase::Decode})
                    {
                        const auto state = compilePlanningForwardStateWork(source.metadata(), device, phase, {1, 32});
                        EXPECT_EQ(state.size(), 3u);
                        for (const auto &layer : state)
                        {
                            const auto &work = std::get<PlanningAttentionStateWork>(layer.operation);
                            EXPECT_EQ(work.query_heads, 4);
                            EXPECT_EQ(work.kv_heads, 1);
                        }
                    }
                }
                return OrchestrationCostEstimate(work, candidate.strategy() == best ? 0.1 : 0.5,
                    0.01, "synthetic cost ranking, not a hardware measurement");
            });
        const auto &winner = selected.candidate();
        ASSERT_EQ(winner.strategy(), best);
        if (best != Strategy::TensorParallel) continue;
        EXPECT_EQ(serializeOrchestrationConfig(winner.config()), serializeOrchestrationConfig(authored.config()));
        EXPECT_FALSE(winner.physicalAdmission().plan().requiredFootprintMismatch(authored.physicalAdmission().plan()));
    }
}
#endif
