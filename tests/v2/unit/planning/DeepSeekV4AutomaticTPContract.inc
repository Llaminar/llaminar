/**
 * @file DeepSeekV4AutomaticTPContract.inc
 * @brief Device-free candidate, source geometry, PMA and ranking checks for issue #100.
 * Included in the registered DeepSeekV4TopologyAdmission preflight suite.
 */
#include "planning/AutomaticOrchestrationPlanner.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "collective/CUDAPeerPushQuote.h"
#include "collective/NativeCollectiveQualifiedLimits.h"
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
    std::array<int, 5> cuda_widths{};
    int cpu_ts = 0, cpu_app = 0;
    visitAutomaticOrchestrationCandidates(request, model, observed, [&](auto candidate) {
        ASSERT_TRUE(candidate.config.moe_routed_expert_plan);
        const auto &plan = *candidate.config.moe_routed_expert_plan;
        const auto bound = deepseek4::DenseDomain::bind(plan, *deepseek4::memoryGeometry(model.memoryProfile()));
        const auto &domain = bound.domain();
        if (bound.isCPU())
        {
            ASSERT_EQ(candidate.membership.discoveryRanks(), (std::vector<int>{0, 1}));
            ASSERT_EQ(domain.participants.size(), 2u);
            if (domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded) ++cpu_ts;
            else if (domain.routed_compute_policy == RoutedExpertComputePolicy::Apportioned) ++cpu_app;
            ExecutionPlanBuilder builder;
            for (int r = 0; r < 2; ++r)
            {
                const auto resolved = ResolvedRankOrchestration::resolve(candidate.config, model,
                    candidate.membership.inventory(), builder, r);
                const auto &assignment = resolved.rankPlan().runtime.retained_local_tp_assignment;
                ASSERT_TRUE(assignment);
                EXPECT_EQ(assignment->worldSize(), 2);
                EXPECT_EQ(assignment->forRank(r).head_count, 4);
            }
            return;
        }
        ASSERT_EQ(candidate.membership.discoveryRanks(), std::vector<int>{0});
        ASSERT_LT(domain.participants.size(), cuda_widths.size());
        ++cuda_widths[domain.participants.size()];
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
    EXPECT_EQ(cuda_widths, (std::array<int, 5>{0, 0, 10, 10, 5}));
    EXPECT_EQ(cpu_ts, 1);
    EXPECT_EQ(cpu_app, 1);
    // A native Q8_0 output-B has 32-element blocks. Two 16-wide groups
    // per participant fit, but the 2/1/1 and 1/1/1/1 group cuts do not.
    auto blocked = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 16, .expert_intermediate = 384});
    auto *output = blocked.findTensor("blk.1.attn_output_b.weight");
    ASSERT_NE(output, nullptr);
    output->type = GGUFTensorType::Q8_0;
    output->size_bytes = output->dimensions[0] * output->dimensions[1] / output->getBlockSize() * output->getTypeSize();
    const PlanningModelMetadata encoded(ModelMemoryProfile::fromGGUF(blocked), 3);
    int cuda_pairs = 0, cpu_pairs = 0;
    visitAutomaticOrchestrationCandidates(request, encoded, observed, [&](auto candidate) {
        EXPECT_EQ(continuationParticipants(candidate.config), 2u);
        const auto bound = deepseek4::DenseDomain::bind(
            *candidate.config.moe_routed_expert_plan, *deepseek4::memoryGeometry(encoded.memoryProfile()));
        if (bound.isCPU()) ++cpu_pairs;
        else ++cuda_pairs;
    });
    EXPECT_EQ(cuda_pairs, 10);
    EXPECT_EQ(cpu_pairs, 2);
    const auto none = [](auto) { FAIL() << "an inadmissible pool reached evaluation"; };
    request.batch_size = 2;
    visitAutomaticOrchestrationCandidates(request, model, observed, none);
    request.batch_size = 1;
    // Apportioned is rejected on CUDA dense TP, but admitted on CPU dense TP.
    request.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
    int apportioned_cpu = 0;
    visitAutomaticOrchestrationCandidates(request, model, observed, [&](auto candidate) {
        const auto bound = deepseek4::DenseDomain::bind(
            *candidate.config.moe_routed_expert_plan, *deepseek4::memoryGeometry(model.memoryProfile()));
        EXPECT_TRUE(bound.isCPU()) << "CUDA dense TP must still reject Apportioned";
        ++apportioned_cpu;
    });
    EXPECT_EQ(apportioned_cpu, 1);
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
    // The FP8 planes of the decode dataflow follow the observed member, too. Without its number of SMs admission pays for them.
    for (const auto &[processors, planes] : {std::pair{0, true}, {114, false}, {128, false}, {132, true}})
    {
        policy.observed_cuda = ObservedCUDAArchitecture{device, 9, 0, processors};
        if (deepseek4::kDeepSeekV4HopperSplitCompiled) EXPECT_EQ(policy.loadsDecodePlanes(device, model.memoryProfile()), planes) << processors;
    }
    policy.observed_cuda = ObservedCUDAArchitecture{device, 8, 6};
    EXPECT_THROW(policy.sharedArithmetic(device, model.memoryProfile()), std::invalid_argument);
    policy.deepseek_v4_family = deepseek4::CountedRoutedArithmetic::ExactQ8;
    EXPECT_EQ(policy.sharedArithmetic(device, model.memoryProfile()), deepseek4::SharedArithmetic::Original);
    EXPECT_FALSE(policy.loadsDecodePlanes(device, model.memoryProfile()));
}

/** @test Replay the exact original capacity decision on a non-contiguous
 * subgroup. Neither an unselected low-capacity GPU nor a one-way edge outside
 * the group can change its quotation. No CUDA runtime or worker is needed. */
TEST(DeepSeekV4TopologyAdmission, AutomaticCUDAPeerQuoteUsesSelectedPhysicalMembers)
{
    using Request = RankOrderedPeerPushRequest;
    auto rank = inventory(1, 4).ranks.front();
    const std::array<int, 4> physical{8, 3, 5, 1};
    rank.p2p_cuda_count = 4;
    rank.p2p_cuda.assign(16, true);
    rank.p2p_cuda[1] = false;
    PlanningCUDAPeerPush facts{Request::Automatic, {}};
    const auto required = PeerPushLayout::blocksFor(rankOrderedPushMaxElements);
    for (std::size_t i = 0; i < physical.size(); ++i)
    {
        rank.gpus[i] = card(DeviceType::CUDA, physical[i], 7);
        facts.resident_blocks.emplace(rank.gpus[i].uuid, i == 1 ? required - 1 : required);
    }
    const std::array chosen{DeviceId::cuda(1), DeviceId::cuda(8), DeviceId::cuda(5)};
    const auto layout = PeerPushLayout::create(rankOrderedPushMaxElements, 3, required);
    const auto quote = facts.project(rank, chosen);
    ASSERT_EQ(quote.size(), chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i)
    {
        EXPECT_EQ(quote[i].device, chosen[i]);
        EXPECT_EQ(quote[i].device_bytes, layout.inboxBytes() + layout.flagBytes() + layout.channelTableBytes());
        EXPECT_EQ(quote[i].metadata_units, 1u);
    }
    rank.p2p_cuda[2] = false;
    EXPECT_TRUE(facts.project(rank, chosen).empty());
    facts.request = Request::Required;
    EXPECT_THROW((void)facts.project(rank, chosen), std::invalid_argument);
    rank.p2p_cuda[2] = true;
    facts.resident_blocks.at(rank.gpus[2].uuid) = required - 1;
    EXPECT_THROW((void)facts.project(rank, chosen), std::invalid_argument);
    facts.request = Request::Automatic;
    EXPECT_TRUE(facts.project(rank, chosen).empty());
    facts.resident_blocks.erase(rank.gpus[2].uuid);
    EXPECT_THROW((void)facts.project(rank, chosen), std::invalid_argument);
    facts.request = Request::Disabled;
    EXPECT_TRUE(facts.project(rank, chosen).empty());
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
    rank.p2p_cuda_count = 2;
    rank.p2p_cuda = {false, true, true, false};
    const PlanningCUDAPeerPush peers{RankOrderedPeerPushRequest::Automatic,
        {{rank.gpus[0].uuid, 512}, {rank.gpus[1].uuid, 384}}};
    const OrchestrationCandidateMemoryPolicy memory{.prefill_bucket_rows = {32, 64},
        .minimum_prefill_sequence_rows = 1, .maximum_cached_prefill_buckets = 8,
        .retained_host_services = test::planningHostServiceBudgets(1),
        .native_graph_objects = test::NativeGraphObjectGeometryRecordedAccess::uniform(),
        .cuda_peer_push = PlanningCUDAPeerPushBudgets{{0, peers}}};
    const std::vector<std::string> common{"-m", file.path(), "--no-mtp", "-c", "512", "--moe-residency-maintenance", "off"};
    auto arguments = common;
    // Compare explicit apply documents, not the parser's pre-resolution InferFromPlacement intent.
    arguments.insert(arguments.end(), {"--planning-mode", "apply", "--expert-tier",
        "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded",
        "--moe-continuation-dense-policy", "tensor-parallel"});
    const auto authored = AdmittedOrchestrationCandidate::admit(
        {Strategy::TensorParallel, ExecutionRankMembership(observed, {0}), parse(arguments)}, source, memory);
    // A pair's two inbox banks, cache-line flags and endpoint table are
    // additional to the 4-byte NCCL control, not a replacement for it. The bound
    // of the library itself is behind all of it, once per card.
    const auto &bill = authored.physicalAdmission().plan();
    const auto library = *nativeCollectiveUpperBytes(DeviceType::CUDA, 1, false, true);
    for (const auto device : {DeviceId::cuda(0), DeviceId::cuda(1)})
    {
        const auto *gpu = bill.find({0, device});
        ASSERT_NE(gpu, nullptr);
        // Inbox, flags and one endpoint table per inline channel (40-channel mid tier / 320 blocks on residency=min(512,384): 5,242,880 inbox + 40,960 flags + 1,280 tables), plus the 4-byte NCCL control.
        EXPECT_EQ(gpu->bytes(PhysicalMemoryOwner::LocalCollective), library + 5'285'124u);
    }
    auto disabled = memory;
    disabled.cuda_peer_push->at(0) = {RankOrderedPeerPushRequest::Disabled, {}};
    const auto ordinary = AdmittedOrchestrationCandidate::admit(
        {Strategy::TensorParallel, ExecutionRankMembership(observed, {0}), parse(arguments)}, source, disabled);
    const auto &ordinary_bill = ordinary.physicalAdmission().plan();
    const auto *host = bill.find({0, DeviceId::cpu()});
    const auto *ordinary_host = ordinary_bill.find({0, DeviceId::cpu()});
    ASSERT_NE(host, nullptr);
    ASSERT_NE(ordinary_host, nullptr);
    EXPECT_EQ(host->bytes(PhysicalMemoryOwner::LocalCollective),
              ordinary_host->bytes(PhysicalMemoryOwner::LocalCollective) + 2 * 65'536u);
    for (const auto device : {DeviceId::cuda(0), DeviceId::cuda(1)})
    {
        const auto *gpu = ordinary_bill.find({0, device});
        ASSERT_NE(gpu, nullptr);
        EXPECT_EQ(gpu->bytes(PhysicalMemoryOwner::LocalCollective), library + 4u);
    }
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
