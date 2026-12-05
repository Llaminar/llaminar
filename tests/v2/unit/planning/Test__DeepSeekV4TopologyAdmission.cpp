/**
 * @file Test__DeepSeekV4TopologyAdmission.cpp
 * @brief Device-free regressions for the DeepSeek-V4 single-dense-owner admission contract.
 *
 * DeepSeekV4Graph has no dense tensor-parallel and no pipeline-stage form
 * (DeepSeekV4TopologySupport.h). The original admission rule rejected only
 * `tp_degree > 1 || pp_degree > 1`. A MoE request is canonicalized into a
 * single-domain ExpertOverlay before TPPPValidator runs, and that installation
 * retires the simple TP selectors (tp_degree becomes 1). The defect: every
 * multi-device form below passed admission and reached graph construction with
 * a multi-participant continuation whose DeepSeek-V4 attention was silently
 * replicated, an execution mode that was never implemented or validated:
 *
 *  - `--tp-devices` over 2 or 3 CUDA devices or CPU NUMA endpoints;
 *  - a compact `--expert-tier` continuation with more than one participant;
 *  - authored pipeline stages, local and cross-rank (a global pipeline's
 *    stage configs no longer carry the parent's stage list);
 *  - automatic candidates: auto proposed multi-device continuations and
 *    pipeline splits for DeepSeek-V4 without consulting validation.
 *
 * Every test runs the real parser/compiler on observed inventory fixtures and
 * first proves, as a negative control, that the original rule accepts the
 * canonical configuration. The supported topology (one continuation device
 * plus any number of routed-expert tiers, including multi-participant ones)
 * stays admitted.
 */
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "config/TPPPValidator.h"
#include "execution/global/GlobalStageTPValidation.h"
#include "execution/global_pp/GlobalPPRankPlanBuilder.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "models/deepseek4/DeepSeekV4TopologySupport.h"
#include "planning/AutomaticOrchestrationCandidates.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"
#include "../../mocks/MockModelContext.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{
/** @return Four-layer DeepSeek-V4 planning identity (64 query heads, one MQA latent), no MTP layers. */
PlanningModelMetadata deepSeekV4Metadata(bool deepseek = true)
{
    ModelMemoryProfile profile;
    profile.architecture = deepseek ? "deepseek4" : "qwen35moe";
    profile.n_layers = 4;
    profile.d_model = 512;
    profile.d_ff = 1536;
    profile.n_heads = 64;
    profile.n_kv_heads = 1;
    profile.head_dim = 8;
    profile.vocab_size = 320;
    profile.max_seq_len = 8192;
    profile.expert_count = 32;
    profile.expert_used_count = 6;
    if (deepseek)
        profile.deepseek_v4 = DeepSeekV4MemoryGeometry{4, 512, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 32, 6,
                                                       2, 1, 64};
    return PlanningModelMetadata(std::move(profile), 4);
}

/** @return Loaded-model view consumed by TPPPValidator, with the same geometry. */
auto deepSeekV4Model()
{
    return test::MockModelContextBuilder().setArchitecture("deepseek4").setBlockCount(4)
        .setEmbeddingLength(512).setHeadCount(64).setHeadCountKV(1)
        .setFeedForwardLength(1536).setVocabSize(320).build();
}

/** @return Observed card; never a discovered driver. */
DeviceInfo card(DeviceType backend, int ordinal, int numa)
{
    DeviceInfo result;
    result.type = backend;
    result.local_device_id = ordinal;
    result.numa_node = numa;
    result.uuid = std::string(deviceTypeToString(backend)) + std::to_string(ordinal);
    result.name = "NVIDIA GeForce RTX 3090";
    result.compute_units = 82;
    return result;
}

/** @brief Every directed peer edge is observed as unavailable. */
void declareNoPeerTopology(ClusterInventory &cluster)
{
    for (auto &rank : cluster.ranks)
        for (const auto family : {DeviceType::CUDA, DeviceType::ROCm})
        {
            const auto count = std::count_if(rank.gpus.begin(), rank.gpus.end(),
                [family](const auto &gpu) { return gpu.type == family; });
            auto &matrix = family == DeviceType::CUDA ? rank.p2p_cuda : rank.p2p_rocm;
            auto &degree = family == DeviceType::CUDA ? rank.p2p_cuda_count : rank.p2p_rocm_count;
            degree = static_cast<int>(count);
            matrix.assign(static_cast<std::size_t>(count * count), false);
        }
}

/**
 * @return One host per rank (rank r on NUMA 7 - 3r) with @p cuda cards on rank 0.
 * @param sockets Observed CPU NUMA endpoints of rank 0 (one means a single-socket host).
 */
ClusterInventory inventory(int ranks, int cuda, int sockets = 1)
{
    ClusterInventory cluster;
    cluster.world_size = ranks;
    for (int rank = 0; rank < ranks; ++rank)
    {
        RankInventory entry;
        entry.rank = entry.local_rank = rank;
        entry.node_id = 0;
        entry.hostname = "node";
        entry.numa_nodes = ranks;
        entry.cpu.numa_node = 7 - rank * 3;
        entry.cpu_cores = 8;
        entry.cpu_worker_threads = 8;
        cluster.ranks.push_back(std::move(entry));
    }
    auto &owner = cluster.ranks.front();
    for (int ordinal = 0; ordinal < cuda; ++ordinal) owner.gpus.push_back(card(DeviceType::CUDA, ordinal, 7));
    if (sockets > 1)
    {
        owner.cpu.numa_node = -1;
        owner.numa_nodes = sockets;
        for (int socket = 0; socket < sockets; ++socket)
        {
            CPUSocketInfo info;
            info.numa_node = 7 - socket * 3;
            owner.cpu_socket_info.push_back(std::move(info));
        }
    }
    declareNoPeerTopology(cluster);
    cluster.buildNodeAggregations();
    return cluster;
}

/** @return Parsed real user input with stable argv storage. */
OrchestrationConfig parse(std::vector<std::string> arguments)
{
    arguments.insert(arguments.begin(), "llaminar2");
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
}

/** @return Production model-aware rank compilation. */
ResolvedRankOrchestration resolve(const OrchestrationConfig &config, const ClusterInventory &cluster, int rank = 0)
{
    ExecutionPlanBuilder builder;
    return ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(), cluster, builder, rank);
}

/** @brief The admission rule before this fix; the negative controls show it accepts each hole. */
bool originalRuleRejects(const OrchestrationConfig &config)
{
    return config.tp_degree > 1 || config.pp_degree > 1;
}

/** @return Whether @p result names exactly @p message among its errors. */
bool hasError(const TPPPValidationResult &result, const char *message)
{
    return std::find(result.errors.begin(), result.errors.end(), std::string(message)) != result.errors.end();
}

/** @return Participants of the continuation domain of a canonical overlay. */
std::size_t continuationParticipants(const OrchestrationConfig &config)
{
    if (!config.moe_routed_expert_plan) return 0;
    const auto &plan = *config.moe_routed_expert_plan;
    for (const auto &domain : plan.domains)
        if (domain.name == plan.continuation_domain) return domain.participants.size();
    return 0;
}
} // namespace

/** @test `--tp-devices` over 2 and 3 CUDA devices or CPU endpoints is rejected after overlay canonicalization. */
TEST(DeepSeekV4TopologyAdmission, SimpleTPDevicesAreRejectedAfterOverlayCanonicalization)
{
    const auto model = deepSeekV4Model();
    for (const auto backend : {DeviceType::CUDA, DeviceType::CPU})
        for (const int width : {2, 3})
        {
            SCOPED_TRACE(::testing::Message() << deviceTypeToString(backend) << " width=" << width);
            auto cluster = inventory(1, backend == DeviceType::CUDA ? width : 0,
                                     backend == DeviceType::CPU ? width : 1);
            OrchestrationConfig config;
            config.mtp.enabled = false;
            for (int index = 0; index < width; ++index)
            {
                const int id = backend == DeviceType::CPU ? 7 - index * 3 : index;
                config.tp_devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                    DeviceId(backend, id), "node", backend == DeviceType::CPU ? id : 7));
            }
            // The authored selectors are rejected as well.
            EXPECT_TRUE(hasError(TPPPValidator::validate(config, *model), deepseek4::kDenseTensorParallelDomainRequired));

            const auto resolved = resolve(config, cluster);
            const auto &canonical = resolved.config();
            ASSERT_EQ(continuationParticipants(canonical), static_cast<std::size_t>(width));
            EXPECT_TRUE(canonical.tp_devices.empty());
            EXPECT_FALSE(originalRuleRejects(canonical)) << "negative control: the original rule accepted this";

            const auto result = TPPPValidator::validate(canonical, *model);
            EXPECT_FALSE(result.valid);
            EXPECT_TRUE(hasError(result, deepseek4::kDenseTensorParallelDomainRequired)) << result.toString();
            EXPECT_FALSE(hasError(result, deepseek4::kPipelineParallelUnimplemented));
        }
}

/** @test A compact homogeneous tier with more than one participant is a dense TP continuation. */
TEST(DeepSeekV4TopologyAdmission, MultiParticipantExpertTierContinuationIsRejected)
{
    const auto model = deepSeekV4Model();
    struct Case { const char *expertTier; int cuda; int ranks; };
    for (const auto &entry : {Case{nullptr, 2, 1}, Case{"capacity=cuda:2;priority=10", 3, 1},
                              Case{"cpu-expert=cpu:7,cpu:4;priority=10", 2, 2}})
    {
        SCOPED_TRACE(entry.expertTier ? entry.expertTier : "no additional tier");
        std::vector<std::string> arguments{"--no-mtp", "--expert-tier", "continuation=cuda:0,cuda:1;priority=0"};
        if (entry.expertTier) arguments.insert(arguments.end(), {"--expert-tier", entry.expertTier});
        const auto cluster = inventory(entry.ranks, entry.cuda);
        for (int rank = 0; rank < entry.ranks; ++rank)
        {
            SCOPED_TRACE(rank);
            const auto resolved = resolve(parse(arguments), cluster, rank);
            const auto &canonical = resolved.config();
            ASSERT_EQ(continuationParticipants(canonical), 2u);
            EXPECT_FALSE(originalRuleRejects(canonical)) << "negative control: the original rule accepted this";
            const auto result = TPPPValidator::validate(canonical, *model);
            EXPECT_TRUE(hasError(result, deepseek4::kDenseTensorParallelDomainRequired)) << result.toString();
        }
    }
}

/** @test One continuation device with routed-expert tiers of any width stays admitted. */
TEST(DeepSeekV4TopologyAdmission, SingleDeviceContinuationOverlaysRemainAdmitted)
{
    const auto model = deepSeekV4Model();
    // ranks: one rank per NUMA node (7, 4); the GPUs belong to rank 0 on NUMA 7.
    struct Case { std::vector<std::string> arguments; int cuda; int ranks; };
    const std::vector<Case> cases{
        {{"--no-mtp", "--device", "cpu:7"}, 0, 1},
        {{"--no-mtp", "--device", "cuda:0"}, 1, 1},
        {{"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0"}, 1, 1},
        {{"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0", "--expert-tier", "capacity=cuda:1;priority=10"}, 2, 1},
        {{"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0",
          "--expert-tier", "capacity=cuda:1,cuda:2;priority=10"}, 3, 1},
        {{"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0", "--expert-tier", "capacity=cpu:7,cpu:4;priority=10"}, 1, 2},
        {{"--no-mtp", "--expert-tier", "continuation=cuda:0;priority=0",
          "--expert-tier", "gpu-expert=cuda:1;priority=10",
          "--expert-tier", "cpu-expert=cpu:7,cpu:4;priority=20"}, 2, 2},
    };
    for (const auto &entry : cases)
    {
        std::string label;
        for (const auto &argument : entry.arguments) label += argument + " ";
        SCOPED_TRACE(label);
        const auto cluster = inventory(entry.ranks, entry.cuda);
        for (int rank = 0; rank < entry.ranks; ++rank)
        {
            const auto resolved = resolve(parse(entry.arguments), cluster, rank);
            const auto result = TPPPValidator::validate(resolved.config(), *model);
            EXPECT_TRUE(result.valid) << "rank " << rank << ": " << result.toString();
        }
    }
}

/** @test Authored local pipeline stages are rejected with the pipeline diagnostic. */
TEST(DeepSeekV4TopologyAdmission, LocalPipelineStagesAreRejected)
{
    const auto model = deepSeekV4Model();
    const auto resolved = resolve(parse({"--no-mtp",
        "--define-domain", "early=cuda:0;scope=single;backend=nccl;owner=0",
        "--define-domain", "late=cuda:1;scope=single;backend=nccl;owner=0",
        "--pp-stage", "0=early:0-1", "--pp-stage", "1=late:2-3"}), inventory(1, 2));
    const auto &canonical = resolved.config();
    EXPECT_FALSE(originalRuleRejects(canonical)) << "negative control: the original rule accepted this";
    const auto result = TPPPValidator::validate(canonical, *model);
    EXPECT_TRUE(hasError(result, deepseek4::kPipelineParallelUnimplemented)) << result.toString();
    EXPECT_FALSE(hasError(result, deepseek4::kDenseTensorParallelDomainRequired));
}

/** @test A cross-rank pipeline is rejected although each stage config is a single device. */
TEST(DeepSeekV4TopologyAdmission, GlobalPipelineStagesAreRejected)
{
    const auto model = deepSeekV4Model();
    auto cluster = inventory(2, 0);
    for (int rank = 0; rank != 2; ++rank)
        cluster.ranks[rank].gpus = {card(DeviceType::CUDA, rank * 4 + 1, cluster.ranks[rank].cpu.numa_node)};
    declareNoPeerTopology(cluster);
    cluster.buildNodeAggregations();
    std::vector<std::string> arguments{"--mpi-procs", "2", "--no-mtp"};
    for (int stage = 0; stage != 2; ++stage)
        arguments.insert(arguments.end(), {"--define-domain", "part" + std::to_string(stage) + "=cuda:" +
            std::to_string(stage * 4 + 1) + ";scope=single;backend=nccl;owner=" + std::to_string(stage),
            "--pp-stage", std::to_string(stage) + "=part" + std::to_string(stage) + ":" + (stage == 0 ? "0-0" : "1-3")});
    const auto requested = parse(arguments);
    for (int rank = 0; rank != 2; ++rank)
    {
        SCOPED_TRACE(::testing::Message() << "rank=" << rank);
        const auto resolved = resolve(requested, cluster, rank);
        ASSERT_TRUE(resolved.globalPipeline());
        for (const auto &stage : resolved.pipelineStages())
        {
            EXPECT_FALSE(originalRuleRejects(stage.config())) << "negative control: the original rule accepted this";
            EXPECT_TRUE(stage.config().pp_stage_definitions.empty());
        }
        const auto result = validateResolvedGlobalStageTP(resolved, *model, rank);
        EXPECT_TRUE(hasError(result, deepseek4::kPipelineParallelUnimplemented)) << result.toString();
    }
}

/**
 * @test Automatic search proposes only single-participant DeepSeek-V4 continuations, all admitted.
 *
 * The control enumerates the identical geometry without the DeepSeek-V4
 * identity: the search space then contains multi-device continuations and
 * pipeline splits, which the original rule admitted for DeepSeek-V4.
 */
TEST(DeepSeekV4TopologyAdmission, AutomaticCandidatesOfferOnlyAdmittedSingleDeviceContinuations)
{
    const auto model = deepSeekV4Model();
    for (const int gpus : {2, 3})
    {
        SCOPED_TRACE(::testing::Message() << "gpus=" << gpus);
        // Rank 0 (NUMA 7) owns the GPUs; rank 1 (NUMA 4) contributes a CPU endpoint.
        const auto cluster = inventory(2, gpus);
        OrchestrationConfig request;
        request.mtp.enabled = false;
        request.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CUDA, DeviceType::CPU};
        request.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{
            OrchestrationStrategy::SingleDevice, OrchestrationStrategy::TensorParallel,
            OrchestrationStrategy::PipelineParallel, OrchestrationStrategy::ExpertOverlay};

        std::size_t control_multi = 0, control_pipelines = 0;
        visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(false), cluster, [&](auto candidate) {
            control_pipelines += candidate.strategy == OrchestrationStrategy::PipelineParallel;
            control_multi += continuationParticipants(candidate.config) > 1;
        });
        EXPECT_GT(control_multi, 0u) << "control: the search space contains multi-device continuations";
        EXPECT_GT(control_pipelines, 0u) << "control: the search space contains pipeline splits";

        std::size_t single = 0, overlays = 0;
        visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(), cluster, [&](auto candidate) {
            SCOPED_TRACE(serializeOrchestrationConfig(candidate.config));
            EXPECT_NE(candidate.strategy, OrchestrationStrategy::PipelineParallel);
            EXPECT_LE(candidate.config.tp_devices.size(), 1u);
            EXPECT_TRUE(candidate.config.pp_stage_definitions.empty());
            if (candidate.config.moe_routed_expert_plan)
            {
                EXPECT_EQ(continuationParticipants(candidate.config), 1u);
                ++overlays;
            }
            else
                ++single;
            ExecutionPlanBuilder builder;
            for (int rank = 0; rank < candidate.membership.inventory().world_size; ++rank)
            {
                const auto resolved = ResolvedRankOrchestration::resolve(candidate.config, deepSeekV4Metadata(),
                    candidate.membership.inventory(), builder, rank);
                const auto result = TPPPValidator::validate(resolved.config(), *model);
                EXPECT_TRUE(result.valid) << "rank " << rank << ": " << result.toString();
            }
        });
        EXPECT_GT(single, 0u);
        EXPECT_GT(overlays, 0u);
    }
}

#include "DeepSeekV4DenseCUDADomainContract.inc"
