/**
 * @file Test__OrchestrationCandidateAdmission.cpp
 * @brief Device-free GGUF-to-complete-candidate admission regressions.
 *
 * These tests compose the real metadata parser, rank compiler and canonical BOM
 * admission without allocating model tensors or touching accelerators. Sparse
 * fixture payloads are not numerical model or graph-execution certification.
 */
#include "../../utils/PlanningHostServiceFixture.h"
#include "../../utils/CPUExecutionTestGeometry.h"
#include "planning/OrchestrationCandidateAdmission.h"
#include "planning/RankMemoryPlanInputs.h"
#include "execution/moe/MoEOverlayLocalCapacityPlanner.h"
#include <set>
#include "config/OrchestrationConfigDocument.h"
#include "../../utils/PlanningGGUFFixture.h"
#include "../../utils/Qwen4ExpPlanningGGUFFixture.h"
#include <gtest/gtest.h>
#include "fixtures/backends/NativeGraphObjectGeometryRecordedAccess.h"

using namespace llaminar2;

namespace
{
    /** @return Separate physical hosts with sparse CPU and GPU ordinal identities. */
    ClusterInventory inventory(DeviceType backend, int remote_hosts = 0)
    {
        ClusterInventory result;
        result.world_size = remote_hosts + 1;
        for (int rank = 0; rank < result.world_size; ++rank)
        {
            RankInventory record;
            record.rank = rank;
            record.node_id = rank;
            record.local_rank = 0;
            record.hostname = "host-" + std::to_string(rank);
            record.cpu.numa_node = 3;
            record.cpu.memory_bytes = 64ull << 30;
            record.cpu.free_memory_bytes = 48ull << 30;
            record.cpu.compute_units = record.cpu_cores = 8;
            record.cpu_worker_threads = 8;
            record.numa_nodes = 1;
            if (backend != DeviceType::CPU && rank == 0)
                record.gpus.push_back({.type = backend, .local_device_id = 2,
                    .memory_bytes = 32ull << 30, .free_memory_bytes = 24ull << 30,
                    .compute_units = 64, .uuid = "observed-card", .numa_node = 3});
            result.ranks.push_back(std::move(record));
        }
        result.buildNodeAggregations();
        return result;
    }

    /** @return One complete explicit candidate from the shared automatic expander. */
    AutomaticOrchestrationCandidate candidate(const PlanningModelSource &source,
        DeviceType backend, int remote_hosts = 0)
    {
        OrchestrationConfig request;
        request.max_seq_len = 1024;
        request.mtp.enabled = source.metadata().memoryProfile().mtp_layer_count > 0;
        request.mtp.graph_capacity_draft_tokens = request.mtp.enabled ? 15 : 0;
        request.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        request.mtp.depth_policy.max_depth = 15;
        request.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        request.model_path = source.path();
        request.automatic_planning.only_backends = remote_hosts ? std::vector{backend, DeviceType::CPU} : std::vector{backend};
        request.automatic_planning.only_strategies = {remote_hosts ? OrchestrationStrategy::ExpertOverlay : OrchestrationStrategy::SingleDevice};
        std::optional<AutomaticOrchestrationCandidate> selected;
        visitAutomaticOrchestrationCandidates(request, source.metadata(), inventory(backend, remote_hosts),
            [&](auto value) {
                const bool continuation_matches = !remote_hosts ||
                    (value.config.moe_routed_expert_plan &&
                     !value.config.moe_routed_expert_plan->domains.empty() &&
                     !value.config.moe_routed_expert_plan->domains.front().participants.empty() &&
                     value.config.moe_routed_expert_plan->domains.front().participants.front().device_type == backend);
                if (continuation_matches &&
                    value.membership.discoveryRanks().size() == static_cast<size_t>(remote_hosts + 1))
                    selected = std::move(value);
            });
        if (!selected) throw std::logic_error("Fixture expander emitted no complete membership");
        return std::move(*selected);
    }

    /** @return Small explicit capture ladder, with unchanged production upload policy. */
    OrchestrationCandidateMemoryPolicy policy()
    {
        return {.prefill_bucket_rows = {32, 64}, .minimum_prefill_sequence_rows = 1,
            .maximum_cached_prefill_buckets = 8, .retained_host_services = test::planningHostServiceBudgets(1),
            .native_graph_objects = test::NativeGraphObjectGeometryRecordedAccess::uniform()};
    }
}

TEST(OrchestrationCandidateAdmission, OrdinaryBOMEqualsTheRuntimeBuilderOnEveryBackend)
{
    test::PlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    {
        SCOPED_TRACE(deviceTypeToString(backend));
        auto proposal = candidate(source, backend);
        proposal.config.model_path = file.path();
        proposal.config.max_cpu_memory_mb = 32768;
        proposal.config.max_gpu_memory_mb = 16384;
        const auto admitted = AdmittedOrchestrationCandidate::admit(std::move(proposal), source, policy());
        ASSERT_EQ(admitted.rankPlans().size(), 1u);
        ASSERT_EQ(admitted.devicePlans().size(), 1u);
        EXPECT_EQ(admitted.devicePlans()[0].world_rank, 0);
        ASSERT_TRUE(admitted.config().execution_rank_selection);
        EXPECT_EQ(*admitted.config().execution_rank_selection, admitted.membership().selection());
        EXPECT_FALSE(admitted.overlayCapacity());
        const auto configs = buildRankMemoryPlanInputs({
            .model = source.metadata().memoryProfile(), .plan = admitted.rankPlans()[0],
            .inventory = admitted.membership().inventory().ranks[0],
            .weight_load_geometry = resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()), policy().weight_load),
            .captured_prefill_buckets = policy().prefill_bucket_rows,
            .max_gpu_memory_bytes = 16ull << 30, .max_cpu_memory_bytes = 32ull << 30});
        const auto expected = MemoryPlanner::planLargestFittingResidentGraphRows(
            source.metadata().memoryProfile(), configs, policy().prefill_bucket_rows);
        EXPECT_EQ(expected.resident_graph_rows, admitted.rankPlans()[0].runtime.resident_graph_rows);
        ASSERT_EQ(expected.device_inputs.size(), 1u);
        EXPECT_EQ(admitted.devicePlans()[0].activation_seq_len, expected.device_inputs[0].activation_seq_len);
        EXPECT_EQ(admitted.devicePlans()[0].device, expected.device_inputs[0].device);
        EXPECT_EQ(expected.memory_plan.admit().plan().totalBytes(), admitted.physicalAdmission().plan().totalBytes());
        EXPECT_FALSE(expected.memory_plan.admit().plan().requiredFootprintMismatch(admitted.physicalAdmission().plan()));
        EXPECT_EQ(serializeOrchestrationConfig(deserializeOrchestrationConfig(serializeOrchestrationConfig(admitted.config()))),
            serializeOrchestrationConfig(admitted.config()));
    }
}

TEST(OrchestrationCandidateAdmission, ZeroUserCapacityFailsTypedWithoutChangingTopology)
{
    test::PlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    {
        auto proposal = candidate(source, backend);
        proposal.config.model_path = file.path();
        proposal.config.max_cpu_memory_mb = proposal.config.max_gpu_memory_mb = 0;
        EXPECT_THROW((void)AdmittedOrchestrationCandidate::admit(proposal, source, policy()), PhysicalMemoryCapacityExhausted);
        EXPECT_EQ(proposal.strategy, OrchestrationStrategy::SingleDevice);
    }
}

TEST(OrchestrationCandidateAdmission, InvalidInputIsNotCapacityRejection)
{
    test::PlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    auto proposal = candidate(source, DeviceType::CPU);
    for (const int defect : {0, 1, 2})
    {
        auto malformed = proposal;
        auto settings = policy();
        if (defect == 0) malformed.config.model_path += ".different";
        if (defect == 1) settings.prefill_bucket_rows.clear();
        if (defect == 2) settings.prefill_bucket_rows.push_back(0);
        try
        {
            (void)AdmittedOrchestrationCandidate::admit(std::move(malformed), source, settings);
            FAIL() << "Malformed candidate was admitted";
        }
        catch (const PhysicalMemoryCapacityExhausted &)
        {
            FAIL() << "Invalid input must not advance a capacity search";
        }
        catch (const std::invalid_argument &) {}
    }
}

/** @brief Direct admission cannot bypass learned-weight validation or price phantom KV. */
TEST(OrchestrationCandidateAdmission, MissingMTPWeightsAreNotCapacityExhaustion)
{
    for (const bool moe : {false, true})
    {
        test::PlanningGGUFFixture file(moe, false);
        PlanningModelSource source(file.path());
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
        {
            auto proposal = candidate(source, backend);
            proposal.config.mtp.enabled = true;
            const auto original = serializeOrchestrationConfig(proposal.config);
            try
            {
                (void)AdmittedOrchestrationCandidate::admit(proposal, source, policy());
                FAIL() << "Missing learned weights were admitted";
            }
            catch (const PhysicalMemoryCapacityExhausted &)
            {
                FAIL() << "Missing learned weights are not a capacity-search rejection";
            }
            catch (const std::invalid_argument &error)
            {
                EXPECT_NE(std::string(error.what()).find("no MTP/nextn metadata or tensors"), std::string::npos);
            }
            EXPECT_EQ(serializeOrchestrationConfig(proposal.config), original);
        }
    }
}

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
TEST(OrchestrationCandidateAdmission, RemoteOverlayAdmitsEveryRankAndRetainsDepthFifteen)
{
    for (const auto format : {GGUFTensorType::F32, GGUFTensorType::F16, GGUFTensorType::BF16})
    {
        test::PlanningGGUFFixture file(true, true, format);
        PlanningModelSource source(file.path());
        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
        for (const int hosts : {1, 2})
        for (const auto mode : {MoERebalanceRuntimeMode::Off, MoERebalanceRuntimeMode::Dynamic})
        {
            SCOPED_TRACE(::testing::Message() << deviceTypeToString(backend) << " hosts=" << hosts
                << " format=" << static_cast<int>(format) << " mode=" << static_cast<int>(mode));
            auto proposal = candidate(source, backend, hosts);
            proposal.config.model_path = file.path();
            proposal.config.moe_rebalance.mode = mode;
            proposal.config.moe_routed_expert_plan->residency_policy = mode == MoERebalanceRuntimeMode::Off
                ? RoutedExpertResidencyPolicy::StaticById : RoutedExpertResidencyPolicy::RoutedTierRebalanced;
            const auto admitted = AdmittedOrchestrationCandidate::admit(std::move(proposal), source, policy());
            ASSERT_TRUE(admitted.overlayCapacity());
            EXPECT_EQ(admitted.overlayCapacity()->physical_memory_admission.get(), &admitted.physicalAdmission());
            EXPECT_EQ(admitted.rankPlans().size(), static_cast<size_t>(hosts + 1));
            EXPECT_TRUE(admitted.physicalAdmission().plan().fits());
            ASSERT_EQ(admitted.devicePlans().size(), static_cast<size_t>(hosts + 1));
            for (const auto &device : admitted.devicePlans())
            {
                EXPECT_TRUE(device.weight_residency.selectsRoutedExperts());
                EXPECT_EQ(device.weight_residency.selectedRoutedExpertsForLayer(0), 0)
                    << "Fixed BOM inputs must not masquerade as final routed quotas";
                EXPECT_GT(device.activation_seq_len, 0);
            }
            for (const auto &rank : admitted.rankPlans())
            {
                EXPECT_EQ(resolveMTPRetainedDraftCapacity(rank.runtime.mtp), 15);
                EXPECT_GE(rank.runtime.resident_graph_rows, resolveMTPRetainedTargetQueryRows(rank.runtime.mtp));
                // A remote CPU expert endpoint keeps its real NUMA ordinal;
                // the root's ordinary loader can separately own CPU0 staging.
                const auto &resources=admitted.physicalAdmission().plan().resources();
                EXPECT_TRUE(std::any_of(resources.begin(),resources.end(),[&](const auto &bom) {
                    return bom.resource().world_rank==rank.rank && bom.resource().device.is_cpu();
                }));
                for(const auto &device:admitted.devicePlans())
                    if(device.world_rank==rank.rank && device.device.is_cpu())
                        EXPECT_NE(admitted.physicalAdmission().plan().find({rank.rank,device.device}),nullptr);
            }
        }
    }
}
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

/**
 * @brief Discovery-time capacity evidence must not become a fixed live quota.
 *
 * GPU context creation happens after automatic search. A changed free-memory
 * observation can alter the maximal resident expert count without changing
 * the selected topology or automatic capacity policy.
 */
TEST(OrchestrationCandidateAdmission, AutomaticOverlayKeepsLiveExpertQuotaAdaptive)
{
    test::PlanningGGUFFixture file(true, true, GGUFTensorType::F16);
    PlanningModelSource source(file.path());
    auto proposal = candidate(source, DeviceType::ROCm, 1);
    proposal.config.model_path = file.path();
    const auto admitted = AdmittedOrchestrationCandidate::admit(
        proposal, source, policy());
    ASSERT_TRUE(admitted.overlayCapacity());
    ASSERT_TRUE(admitted.config().moe_routed_expert_plan);
    ASSERT_EQ(admitted.config().moe_routed_expert_plan->routed_tiers.size(), 2u);
    for (const auto &tier : admitted.config().moe_routed_expert_plan->routed_tiers)
        EXPECT_TRUE(tier.resolved_live_experts_per_layer.empty());

    auto lower_free_inventory = proposal.membership.inventory();
    lower_free_inventory.ranks[0].gpus[0].free_memory_bytes -= 1ull << 20;
    lower_free_inventory.buildNodeAggregations();
    proposal.membership = ExecutionRankMembership(
        lower_free_inventory, proposal.membership.discoveryRanks());
    const auto refreshed = AdmittedOrchestrationCandidate::admit(
        std::move(proposal), source, policy());
    ASSERT_TRUE(refreshed.overlayCapacity());
    for (const auto &tier : refreshed.config().moe_routed_expert_plan->routed_tiers)
        EXPECT_TRUE(tier.resolved_live_experts_per_layer.empty());
    const auto restored = deserializeOrchestrationConfig(
        serializeOrchestrationConfig(refreshed.config()));
    for (const auto &tier : restored.moe_routed_expert_plan->routed_tiers)
        EXPECT_TRUE(tier.resolved_live_experts_per_layer.empty());
}

TEST(OrchestrationCandidateAdmission, PipelineAdmissionIncludesTheNonRootPhysicalBOM)
{
    test::PlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    OrchestrationConfig request;
    request.model_path = file.path();
    request.max_seq_len = 1024;
    request.automatic_planning.only_backends = {DeviceType::CPU};
    request.automatic_planning.only_strategies = {OrchestrationStrategy::PipelineParallel};
    int seen = 0;
    visitAutomaticOrchestrationCandidates(request, source.metadata(), inventory(DeviceType::CPU, 1),
        [&](auto value) {
            ++seen;
            const auto complete = AdmittedOrchestrationCandidate::admit(value, source, policy());
            EXPECT_EQ(complete.rankPlans().size(), 2u);
            EXPECT_EQ(complete.physicalAdmission().plan().resources().size(), 2u);
            auto exhausted = value.membership.inventory();
            exhausted.ranks[1].cpu.free_memory_bytes = 0;
            value.membership = ExecutionRankMembership(exhausted, {0, 1});
            EXPECT_THROW((void)AdmittedOrchestrationCandidate::admit(std::move(value), source, policy()), PhysicalMemoryCapacityExhausted);
        });
    EXPECT_EQ(seen, 2);
}

/** @test Diagnostic budget keys preserve the same CPU NUMA identity as canonical typed PMA keys. */
TEST(OrchestrationCandidateAdmission, BoundPhysicalBudgetIdentityPreservesCpuNumaOrdinal)
{
    std::set<std::string> identities;
    for(const auto device:{DeviceId::cpu(),DeviceId{DeviceType::CPU,1},DeviceId{DeviceType::CPU,3},
        DeviceId::cuda(0),DeviceId::rocm(0)})
    {
        const auto identity=MoEOverlayLocalCapacityPlanner::physicalResourceId(0,device);
        EXPECT_TRUE(identities.insert(identity).second)<<identity;
        EXPECT_EQ(identity,MoEOverlayLocalCapacityPlanner::physicalResourceId(0,device));
        EXPECT_NE(identity,MoEOverlayLocalCapacityPlanner::physicalResourceId(1,device));
    }
    EXPECT_THROW(MoEOverlayLocalCapacityPlanner::physicalResourceId(-1,DeviceId::cpu()),std::invalid_argument);
    EXPECT_THROW(MoEOverlayLocalCapacityPlanner::physicalResourceId(0,DeviceId::invalid()),std::invalid_argument);
}

/** @test Counts-only MoE search quotes original multi-rank pipeline alternatives through one PMA. */
TEST(OrchestrationCandidateAdmission, CountsOnlyAdmitsGlobalMoEPipelineAlongsideOverlay)
{
    test::PlanningGGUFFixture file(true, false, GGUFTensorType::Q4_0, 256, std::nullopt, 8,
        test::PlanningGGUFFixture::Geometry::Directory, 4);
    PlanningModelSource source(file.path());
    auto observed = inventory(DeviceType::CUDA, 1);
    auto &gpus = observed.ranks.front().gpus;
    auto second = gpus.front();
    second.local_device_id = 5;
    second.uuid = "second-observed-card";
    gpus.push_back(second);
    observed.ranks.front().p2p_cuda_count = 2;
    observed.ranks.front().p2p_cuda = {true, true, true, true};
    observed.ranks.back().node_id = observed.ranks.front().node_id;
    observed.ranks.back().hostname = observed.ranks.front().hostname;
    observed.ranks.back().local_rank = 1;
    observed.ranks.back().cpu.numa_node = 7;
    for (auto &rank : observed.ranks)
        rank.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    observed.buildNodeAggregations();

    OrchestrationConfig request;
    request.model_path = source.path();
    request.max_seq_len = 128;
    request.mtp.enabled = false;
    request.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
    request.automatic_planning.only_backends = {DeviceType::CUDA, DeviceType::CPU};
    request.automatic_planning.device_counts = {{DeviceType::CUDA, 2}, {DeviceType::CPU, 2}};
    auto memory = policy();
    memory.retained_host_services = test::planningHostServiceBudgets(2);
    std::optional<AutomaticOrchestrationCandidate> pipeline;
    std::optional<AutomaticOrchestrationCandidate> overlay;
    visitAutomaticOrchestrationCandidates(request, source.metadata(), observed, [&](auto value) {
        if (value.membership.discoveryRanks().size() != 2u)
            return;
        if (!pipeline && value.strategy == OrchestrationStrategy::PipelineParallel)
            pipeline = std::move(value);
        else if (!overlay && value.strategy == OrchestrationStrategy::ExpertOverlay)
            overlay = std::move(value);
    });
    ASSERT_TRUE(pipeline);
    ASSERT_TRUE(overlay);

    const auto admitted = AdmittedOrchestrationCandidate::admit(*pipeline, source, memory);
    ASSERT_TRUE(admitted.pipelineMemory());
    ASSERT_TRUE(admitted.pipelineMemory()->globalPipeline());
    ASSERT_EQ(admitted.rankPlans().size(), 2u);
    std::set<int> physical_ranks;
    for (const auto &device : admitted.devicePlans())
    {
        physical_ranks.insert(device.world_rank);
        EXPECT_GT(device.activation_seq_len, 0);
        EXPECT_NE(admitted.physicalAdmission().plan().find({device.world_rank, device.device}), nullptr);
    }
    EXPECT_EQ(physical_ranks, (std::set{0, 1}));
    EXPECT_EQ(admitted.rankPlans()[0].rank, 0);
    EXPECT_EQ(admitted.rankPlans()[1].rank, 1);
    for (int layer = 0; layer < source.metadata().mainLayerCount(); ++layer)
        EXPECT_TRUE(admitted.expertLayer(layer));
    EXPECT_TRUE(AdmittedOrchestrationCandidate::admit(*overlay, source, memory).overlayCapacity());

    auto too_small = pipeline->membership.inventory();
    too_small.ranks[1].cpu.free_memory_bytes = 1024;
    too_small.buildNodeAggregations();
    pipeline->membership = ExecutionRankMembership(too_small, pipeline->membership.discoveryRanks());
    EXPECT_THROW((void)AdmittedOrchestrationCandidate::admit(*pipeline, source, memory),
                 PhysicalMemoryCapacityExhausted);
}

/**
 * @test Single-GPU CUDA serving admission prices Qwen4Exp through GPUServingRequest
 *       (with most_bytes=0 mandatory session sizing) so --parallel 4 -c 65536 fits on a single
 *       card where the old 4x ring-KV formula exhausts VRAM.
 */
TEST(OrchestrationCandidateAdmission, SingleGPUCUDAQwen4ExpServingAdmitsPagedPoolWithinSingleCardBudget)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());

    ClusterInventory observed;
    observed.world_size = 1;
    RankInventory rank;
    rank.rank = 0;
    rank.node_id = 0;
    rank.local_rank = 0;
    rank.hostname = "l4-host";
    rank.cpu.numa_node = 0;
    rank.cpu.memory_bytes = 64ull << 30;
    rank.cpu.free_memory_bytes = 48ull << 30;
    rank.cpu.compute_units = rank.cpu_cores = 12;
    rank.cpu_worker_threads = 12;
    rank.numa_nodes = 1;
    // Qwen4ExpPlanningGGUFFixture encodes the full 48-layer, 512-expert Q4_0 QFN geometry (~68 GiB weights).
    // Admit on a spacious card first to measure exact paged-serving GPU BOM, then tighten VRAM to just
    // 256 MiB above that BOM and prove paged serving still fits while 4-seat ring-KV overflows.
    DeviceInfo gpu;
    gpu.type = DeviceType::CUDA;
    gpu.local_device_id = 0;
    gpu.memory_bytes = 128ull << 30;
    gpu.free_memory_bytes = 120ull << 30;
    gpu.compute_units = 58;
    gpu.uuid = "l4-card";
    gpu.numa_node = 0;
    gpu.compute_capability_major = 8;
    gpu.compute_capability_minor = 9;
    gpu.native_isa = "sm_89";
    rank.gpus.push_back(std::move(gpu));
    observed.ranks.push_back(std::move(rank));
    observed.buildNodeAggregations();

    OrchestrationConfig request;
    request.model_path = source.path();
    request.serve_mode = true;
    request.parallel = 4;
    request.batch_size = 4;
    request.max_seq_len = 65536;
    request.kv_cache_precision = "q8_1";
    request.mtp.enabled = false;
    request.prefix_cache.enabled = true;
    request.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
    request.prefix_cache.ram_budget_bytes = 16ull << 30;
    request.prefix_cache.disk_budget_bytes = 16ull << 30;
    request.ngram_table_policy.storage = ImmutableRowStoragePreference::MemoryMapped;
    request.automatic_planning.only_backends = std::vector{DeviceType::CUDA};
    request.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::SingleDevice};

    std::optional<AutomaticOrchestrationCandidate> proposal;
    visitAutomaticOrchestrationCandidates(request, source.metadata(), observed, [&](auto value) {
        proposal = std::move(value);
    });
    ASSERT_TRUE(proposal.has_value());

    auto mem_policy = policy();
    mem_policy.prefill_bucket_rows = {64, 128, 256, 512};

    const auto wide_admitted = AdmittedOrchestrationCandidate::admit(*proposal, source, mem_policy);
    const auto *wide_gpu_bom = wide_admitted.physicalAdmission().plan().find({0, DeviceId::cuda(0)});
    ASSERT_NE(wide_gpu_bom, nullptr);
    const std::size_t tight_vram = wide_gpu_bom->totalBytes() + (256ull << 20);

    auto tight_inventory = observed;
    tight_inventory.ranks[0].gpus[0].free_memory_bytes = tight_vram;
    tight_inventory.ranks[0].gpus[0].memory_bytes = tight_vram + (1ull << 30);
    tight_inventory.buildNodeAggregations();
    auto tight_proposal = *proposal;
    tight_proposal.membership = ExecutionRankMembership(tight_inventory, {0});

    const auto admitted = AdmittedOrchestrationCandidate::admit(tight_proposal, source, mem_policy);
    ASSERT_EQ(admitted.devicePlans().size(), 1u);
    const auto &dev = admitted.devicePlans().front();
    ASSERT_TRUE(dev.gpu_serving_request.has_value());
    EXPECT_EQ(dev.gpu_serving_request->seats, 4);
    EXPECT_EQ(dev.gpu_serving_request->geometry.page_tokens, 64);
    EXPECT_EQ(dev.gpu_serving_request->most_bytes, std::optional<std::size_t>{0u});
    EXPECT_TRUE(dev.gpu_serving_request->lower_tier.has_value());
    EXPECT_EQ(dev.batch_size, 1);
    EXPECT_TRUE(admitted.physicalAdmission().plan().fits());

    // Contrast: identical 4-seat non-serving ring-KV admission overflows the exact same tight VRAM!
    auto ring_proposal = tight_proposal;
    ring_proposal.config.serve_mode = false;
    ring_proposal.config.local_requests = false;
    ring_proposal.config.prefix_cache.enabled = false;
    EXPECT_THROW((void)AdmittedOrchestrationCandidate::admit(std::move(ring_proposal), source, mem_policy),
                 PhysicalMemoryCapacityExhausted);

    // FP16 vs Q8_1 KV precision pricing & power-of-two step-down on non-power-of-two bucket ladders:
    // 1) FP16 mandatory KV BOM is strictly larger than Q8_1 for the exact same context and seats.
    auto fp16_proposal = *proposal;
    fp16_proposal.config.kv_cache_precision = "fp16";
    const auto fp16_wide = AdmittedOrchestrationCandidate::admit(fp16_proposal, source, mem_policy);
    const auto *fp16_wide_bom = fp16_wide.physicalAdmission().plan().find({0, DeviceId::cuda(0)});
    ASSERT_NE(fp16_wide_bom, nullptr);
    EXPECT_GT(fp16_wide_bom->bytes(PhysicalMemoryOwner::KVCache),
              wide_gpu_bom->bytes(PhysicalMemoryOwner::KVCache));
    EXPECT_EQ(fp16_wide.devicePlans().front().kv_precision, "FP16");
    EXPECT_EQ(wide_admitted.devicePlans().front().kv_precision, "Q8_1");

    // 2) When 512-row bucket overflows VRAM on a ladder containing non-power-of-two buckets (448, 384),
    //    planLargestFittingResidentGraphRows steps cleanly to 256 so activation_seq_len == chunk_tokens == 256
    //    (preventing active_rows=448 vs chunk_tokens=256 workspace mismatch at capture time).
    auto stepdown_policy = mem_policy;
    stepdown_policy.prefill_bucket_rows = {64, 128, 256, 384, 448, 512};
    const std::size_t below_512_vram = fp16_wide_bom->totalBytes() - (16ull << 20);
    auto stepdown_inv = observed;
    stepdown_inv.ranks[0].gpus[0].free_memory_bytes = below_512_vram;
    stepdown_inv.ranks[0].gpus[0].memory_bytes = below_512_vram + (1ull << 30);
    stepdown_inv.buildNodeAggregations();
    fp16_proposal.membership = ExecutionRankMembership(stepdown_inv, {0});
    const auto fp16_stepdown = AdmittedOrchestrationCandidate::admit(fp16_proposal, source, stepdown_policy);
    const auto &sd_dev = fp16_stepdown.devicePlans().front();
    ASSERT_TRUE(sd_dev.gpu_serving_request.has_value());
    EXPECT_EQ(sd_dev.activation_seq_len, 256);
    EXPECT_EQ(sd_dev.gpu_serving_request->geometry.chunk_tokens, 256);
    EXPECT_EQ(fp16_stepdown.rankPlans().front().runtime.resident_graph_rows, 256);
    EXPECT_TRUE(fp16_stepdown.physicalAdmission().plan().fits());

    // Unsupported GPU lower-tier storage mode (disk without RAM) is rejected as invalid_argument, not capacity exhaustion.
    auto bad_disk = *proposal;
    bad_disk.config.prefix_cache.storage_mode = PrefixCacheStorageMode::Disk;
    try
    {
        (void)AdmittedOrchestrationCandidate::admit(std::move(bad_disk), source, mem_policy);
        FAIL() << "Disk-only GPU prefix storage should have been refused";
    }
    catch (const PhysicalMemoryCapacityExhausted &)
    {
        FAIL() << "Unsupported GPU prefix storage mode must not be misclassified as capacity exhaustion";
    }
    catch (const std::invalid_argument &error)
    {
        EXPECT_NE(std::string(error.what()).find("--prefix-cache-storage disk"), std::string::npos) << error.what();
    }

    // Non-power-of-two GPU page size (--prefix-cache-block-size 48 with --prefill-max-bucket-size 480)
    // must fail cleanly with std::invalid_argument rather than returning an unsealed MemoryPlan (std::logic_error).
    auto bad_page = *proposal;
    bad_page.config.prefix_cache.block_size = 48;
    bad_page.config.prefill_max_bucket_size = 480;
    try
    {
        (void)AdmittedOrchestrationCandidate::admit(std::move(bad_page), source, mem_policy);
        FAIL() << "Non-power-of-two GPU page size should have been refused";
    }
    catch (const std::invalid_argument &error)
    {
        EXPECT_NE(std::string(error.what()).find("power of two"), std::string::npos) << error.what();
    }
}

/**
 * @test Single-CPU serving admission declares PackedCPUServingRequest with MTP shifted pool support.
 */
TEST(OrchestrationCandidateAdmission, SingleCPUServingAdmitsPackedCPUPagedPool)
{
    test::Qwen4ExpPlanningGGUFFixture file(/*with_predictor=*/true);
    PlanningModelSource source(file.path());

    auto observed = inventory(DeviceType::CPU);
    observed.ranks[0].cpu.memory_bytes = 512ull << 30;
    observed.ranks[0].cpu.free_memory_bytes = 480ull << 30;
    observed.ranks[0].cpu_execution = test::kSyntheticCPUExecutionGeometry;
    observed.buildNodeAggregations();

    OrchestrationConfig request;
    request.model_path = source.path();
    request.serve_mode = true;
    request.parallel = 4;
    request.batch_size = 4;
    request.max_seq_len = 2048;
    request.mtp.enabled = true;
    request.mtp.graph_capacity_draft_tokens = 15;
    request.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    request.mtp.depth_policy.max_depth = 15;
    request.prefix_cache.enabled = true;
    request.prefix_cache.ram_budget_bytes = 16ull << 30;
    request.ngram_table_policy.storage = ImmutableRowStoragePreference::MemoryMapped;
    request.automatic_planning.only_backends = std::vector{DeviceType::CPU};
    request.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::SingleDevice};

    std::optional<AutomaticOrchestrationCandidate> proposal;
    visitAutomaticOrchestrationCandidates(request, source.metadata(), observed, [&](auto value) {
        proposal = std::move(value);
    });
    ASSERT_TRUE(proposal.has_value());

    const auto admitted = AdmittedOrchestrationCandidate::admit(std::move(*proposal), source, policy());
    ASSERT_EQ(admitted.devicePlans().size(), 1u);
    const auto &dev = admitted.devicePlans().front();
    ASSERT_TRUE(dev.packed_cpu_serving_request.has_value());
    EXPECT_GT(dev.packed_cpu_serving_request->mtp_verifier_rows, 0);
    EXPECT_EQ(dev.batch_size, 4);
    EXPECT_TRUE(admitted.physicalAdmission().plan().fits());
}
