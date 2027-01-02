/**
 * @file Test__DeepSeekV4TopologyAdmission.cpp
 * @brief Device-free regressions for DeepSeek-V4 dense ownership and automatic search.
 *
 * DeepSeekV4Graph admits original-source CUDA TP but no pipeline split.
 * The original admission rule rejected only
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
 * Negative controls lack original source ownership. Positive controls use a
 * complete directory, compare authored and automatic TP and preserve the
 * independently admitted singleton and expert-only alternatives.
 */
#include "execution/moe/MoEOverlayDecodeCapacity.h"
#include "planning/SpeculativePlacement.h"
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "config/TPPPValidator.h"
#include "execution/global/GlobalStageTPValidation.h"
#include "execution/global_pp/GlobalPPRankPlanBuilder.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "config/OrchestrationStartupPolicy.h"
#include "models/ModelCapabilities.h"
#include "models/deepseek4/DeepSeekV4TopologySupport.h"
#include "planning/AutomaticOrchestrationCandidates.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"
#include "../../mocks/MockModelContext.h"
#include "../models/deepseek4/DeepSeekV4MetadataFixture.h"

#include <tuple>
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

/** @test A server learns before loading that its placement has no serving bodies; the same placement stays open to other commands. */
TEST(DeepSeekV4TopologyAdmission, ServeIsRefusedFromTheResolvedPlanBeforeLoading)
{
    auto directory = test::deepSeekV4MetadataFixture(512, {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 512});
    for (auto &tensor : directory.tensors)
        if (tensor.name.ends_with("_exps.weight"))
        {
            // CPU and CUDA shards need experts with native source blocks.
            tensor.type = GGUFTensorType::Q8_0;
            tensor.size_bytes = tensor.size_bytes / 4 / 32 * 34;
        }
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);
    const std::vector<std::string> cards{"--no-mtp", "--moe-continuation-dense-policy", "tensor-parallel", "--tp-allreduce-precision",
        "fp32", "--moe-residency-maintenance", "off", "--expert-tier",
        "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded"};
    const auto with = [&](std::vector<std::string> more) { auto all = cards; all.insert(all.end(), more.begin(), more.end()); return all; };
    struct Case { std::vector<std::string> arguments; int cuda; int ranks; const char *refusal; bool cpu_experts = false; };
    const std::vector<Case> cases{
        {{"--no-mtp", "--device", "cpu:7"}, 0, 1, ""},
        {{"--no-mtp", "--device", "cuda:0"}, 1, 1, ""},
        {cards, 2, 1, ""},
        {with({"--expert-tier", "capacity=cpu:7,cpu:4;priority=10;scope=node_local;expert_compute=tensor-sharded"}), 2, 2,
            "", true},
        {{"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0", "--expert-tier", "capacity=cpu:7,cpu:4;priority=10"}, 1, 2,
            "2 expert tier(s) in 2 domain(s)"},
    };
    ExecutionPlanBuilder builder;
    for (const auto &entry : cases)
        for (const int parallel : {1, 4})
            for (int rank = 0; rank < entry.ranks; ++rank)
            {
                SCOPED_TRACE(testing::Message() << entry.arguments.back() << " parallel " << parallel << " rank " << rank);
                auto config = parse(entry.arguments);
                RuntimeConfig runtime;
                const auto refusal = [&]() -> std::string {
                    try
                    {
                        const auto resolved = ResolvedRankOrchestration::resolve(config, model, inventory(entry.ranks, entry.cuda), builder, rank);
                        runtime = resolved.rankPlan().runtime;
                        return resolved.serveRefusal(model);
                    }
                    catch (const std::invalid_argument &error) { return error.what(); }
                };
                EXPECT_EQ(refusal(), "") << "only a server is refused";
                EXPECT_EQ(runtime.overlay_serving_seats, 0) << "without a server there is no session";
                config.serve_mode = true;
                config.batch_size = parallel;
                const auto text = refusal();
                if (*entry.refusal) EXPECT_NE(text.find(entry.refusal), std::string::npos) << text;
                else EXPECT_EQ(text, "");
                if (!entry.cpu_experts) { EXPECT_EQ(runtime.overlay_serving_seats, 0); continue; }
                // Every rank sizes its decode step for all seats; only the rank of the cards opens the session.
                EXPECT_EQ(runtime.overlay_serving_seats, parallel);
                EXPECT_EQ(runtime.gpu_serving_group_seats, rank == 0 ? parallel : 0);
                EXPECT_EQ(runtime.batch_size, 1);
                const auto decode = MoEOverlayDecodeCapacity::of(ResolvedRankOrchestration::resolve(config, model, inventory(entry.ranks, entry.cuda), builder, rank).rankPlan(), runtime.mtp);
                EXPECT_EQ(std::tuple(decode.rows, decode.requests, decode.draft_depth), std::tuple(parallel, parallel, 0));
                config.batch_size = 9;
                EXPECT_NE(refusal().find("at most 8 requests together (--parallel 9)"), std::string::npos);
                config.batch_size = parallel;
                config.mmproj_path = "projector.gguf"; // Never opened: the refusal comes first.
                const auto images = refusal();
                EXPECT_NE(images.find("text only; start without --mmproj"), std::string::npos) << images;
            }
}

/** @test Authored local pipeline stages are admitted for DeepSeek-V4. */
TEST(DeepSeekV4TopologyAdmission, LocalPipelineStagesAreAdmitted)
{
    const auto model = deepSeekV4Model();
    const auto resolved = resolve(parse({"--no-mtp",
        "--define-domain", "early=cuda:0;scope=single;backend=nccl;owner=0",
        "--define-domain", "late=cuda:1;scope=single;backend=nccl;owner=0",
        "--pp-stage", "0=early:0-1", "--pp-stage", "1=late:2-3"}), inventory(1, 2));
    const auto &canonical = resolved.config();
    EXPECT_FALSE(originalRuleRejects(canonical)) << "negative control: the original rule accepted this";
    const auto result = TPPPValidator::validate(canonical, *model);
    EXPECT_TRUE(result.valid) << result.toString();
}

/** @test Cross-rank pipeline stages are admitted for DeepSeek-V4. */
TEST(DeepSeekV4TopologyAdmission, GlobalPipelineStagesAreAdmitted)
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
        EXPECT_TRUE(result.valid) << result.toString();
    }
}

/**
 * @test Without original expert sources, dense TP continuations are rejected while
 *       single-device, ExpertOverlay, and single-device-per-stage pipeline candidates remain admitted.
 */
TEST(DeepSeekV4TopologyAdmission, AutomaticCandidatesRequireOriginalSourcesForDenseTP)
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

        std::size_t single = 0, overlays = 0, pipelines = 0;
        visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(), cluster, [&](auto candidate) {
            SCOPED_TRACE(serializeOrchestrationConfig(candidate.config));
            EXPECT_NE(candidate.strategy, OrchestrationStrategy::TensorParallel);
            EXPECT_LE(candidate.config.tp_devices.size(), 1u);
            if (candidate.strategy == OrchestrationStrategy::PipelineParallel)
            {
                EXPECT_GT(candidate.config.pp_stage_definitions.size(), 1u);
                ++pipelines;
            }
            else if (candidate.config.moe_routed_expert_plan)
            {
                EXPECT_EQ(continuationParticipants(candidate.config), 1u);
                ++overlays;
            }
            else
            {
                ++single;
            }
            ExecutionPlanBuilder builder;
            for (int rank = 0; rank < candidate.membership.inventory().world_size; ++rank)
            {
                const auto resolved = ResolvedRankOrchestration::resolve(candidate.config, deepSeekV4Metadata(),
                    candidate.membership.inventory(), builder, rank);
                const auto result = resolved.globalPipeline()
                    ? validateResolvedGlobalStageTP(resolved, *model, rank)
                    : TPPPValidator::validate(resolved.config(), *model);
                EXPECT_TRUE(result.valid) << "rank " << rank << ": " << result.toString();
            }
        });
        EXPECT_GT(single, 0u);
        EXPECT_GT(overlays, 0u);
        EXPECT_GT(pipelines, 0u);
    }
}

/**
 * @test The automatic search does not propose cards with CPU shards for this model, so a refusal of that placement cannot end the search.
 * If it ever does, it has to leave out what resolve() refuses for a server: images, a drafter and more than eight requests.
 */
TEST(DeepSeekV4TopologyAdmission, AutomaticServeDoesNotProposeCPUShardsBesideTheCards)
{
    auto directory = test::deepSeekV4MetadataFixture(512, {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 512});
    for (auto &tensor : directory.tensors)
        if (tensor.name.ends_with("_exps.weight"))
        {
            tensor.type = GGUFTensorType::Q8_0;
            tensor.size_bytes = tensor.size_bytes / 4 / 32 * 34;
        }
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);
    OrchestrationConfig request;
    request.serve_mode = true;
    request.mtp.enabled = false;
    request.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
    request.mmproj_path = "projector.gguf";
    std::size_t proposals = 0;
    visitAutomaticOrchestrationCandidates(request, model, inventory(2, 2), [&](auto candidate) {
        ++proposals;
        const auto &plan = candidate.config.moe_routed_expert_plan;
        EXPECT_FALSE(plan && hasMappedGPUCPUIntermediateShardTopology(*plan));
    });
    EXPECT_GT(proposals, 0u);
}

#include "DeepSeekV4DenseCUDADomainContract.inc"
#include "DeepSeekV4AutomaticTPContract.inc"

namespace
{
/** @return @p cluster with @p rocm observed ROCm cards added to rank 0 (NUMA 7). */
ClusterInventory withROCm(ClusterInventory cluster, int rocm)
{
    auto &owner = cluster.ranks.front();
    for (int ordinal = 0; ordinal < rocm; ++ordinal) owner.gpus.push_back(card(DeviceType::ROCm, ordinal, 7));
    declareNoPeerTopology(cluster);
    cluster.buildNodeAggregations();
    return cluster;
}

/** @return The invalid_argument message of @p action, or an empty string when it succeeds. */
template<class Action>
std::string rejection(Action &&action)
{
    try { action(); }
    catch (const std::invalid_argument &error) { return error.what(); }
    return {};
}
} // namespace

/**
 * @test One ROCm GPU may run the whole model. Every plan that divides the model
 * or its experts between a ROCm GPU and anything else is rejected at plan
 * admission, before any weight loads. The control model admits the same tiers.
 */
TEST(DeepSeekV4TopologyAdmission, ROCmIsAdmittedOnlyAsOneWholeModelGPU)
{
    constexpr auto caps = modelCapabilitiesOf(kDeepSeekV4Architecture);
    static_assert(caps.compute.rocm && caps.rocm_whole_model_only);
    static_assert(!modelCapabilitiesOf("qwen35moe").rocm_whole_model_only);
    ExecutionPlanBuilder builder;
    const auto verdict = [&](const std::vector<std::string> &arguments, const ClusterInventory &cluster, bool deepseek = true) {
        const auto config = parse(arguments);
        return rejection([&] { (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(deepseek), cluster, builder, 0); });
    };
    const auto cluster = withROCm(inventory(1, 1), 2);
    EXPECT_EQ(verdict({"--no-mtp", "--device", "rocm:0"}, cluster), "");
    EXPECT_EQ(verdict({"--no-mtp", "--device", "rocm:1"}, cluster), "");
    const std::vector<std::vector<std::string>> divided{
        {"--no-mtp", "--expert-tier", "continuation=cuda:0;priority=0", "--expert-tier", "gpu=rocm:0;priority=10"},
        {"--no-mtp", "--expert-tier", "continuation=cpu:7;priority=0", "--expert-tier", "gpu=rocm:0,rocm:1;priority=10"},
    };
    for (const auto &arguments : divided)
    {
        std::string label;
        for (const auto &argument : arguments) label += argument + " ";
        SCOPED_TRACE(label);
        EXPECT_EQ(verdict(arguments, cluster), caps.rocm_whole_model_message);
        EXPECT_NE(verdict(arguments, cluster, false), caps.rocm_whole_model_message);
    }
}

/**
 * @test Automatic search proposes each ROCm GPU alone for DeepSeek-V4 and never
 * beside another device; the control model's search does combine them.
 */
TEST(DeepSeekV4TopologyAdmission, AutomaticCandidatesUseROCmOnlyAsOneWholeModelGPU)
{
    const auto cluster = withROCm(inventory(1, 1), 2);
    const auto usesROCm = [](const OrchestrationConfig &config) {
        auto text = serializeOrchestrationConfig(config);
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text.find("rocm") != std::string::npos;
    };
    OrchestrationConfig request;
    request.mtp.enabled = false;
    request.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CUDA, DeviceType::ROCm, DeviceType::CPU};
    const auto count = [&](bool deepseek) {
        std::pair<std::size_t, std::size_t> found{}; // Alone, combined.
        visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(deepseek), cluster, [&](auto candidate) {
            if (!usesROCm(candidate.config)) return;
            ++(candidate.strategy == OrchestrationStrategy::SingleDevice ? found.first : found.second);
        });
        return found;
    };
    const auto deepseek = count(true), control = count(false);
    EXPECT_EQ(deepseek.first, 2u);
    EXPECT_EQ(deepseek.second, 0u);
    EXPECT_GT(control.second, 0u) << "control: the search space combines ROCm with other devices";
}

/** @test Image support is declared per continuation backend; ROCm stays off independently of compute. */
TEST(DeepSeekV4TopologyAdmission, PromptImagesAreDeclaredPerBackend)
{
    constexpr auto caps = modelCapabilitiesOf(kDeepSeekV4Architecture);
    static_assert(caps.prompt_images.cpu && caps.prompt_images.cuda && !caps.prompt_images.rocm);
    static_assert(!modelCapabilitiesOf("qwen35moe").prompt_images.any());
    static_assert(caps.dense_tensor_parallel == ModelDenseTensorParallel::OriginalDomainFP32);
    static_assert(caps.requiresFP32DenseCollectives());
    ExecutionPlanBuilder builder;
    const auto cluster = inventory(1, 1);
    const auto config = parse({"--no-mtp", "--device", "cuda:0", "--mmproj", "/nonexistent/mmproj.gguf"});
    EXPECT_NE(rejection([&] { (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(), cluster, builder, 0); }),
        std::string(modelCapabilitiesOf("qwen35moe").prompt_images_message));
    EXPECT_EQ(rejection([&] { (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(false), cluster, builder, 0); }),
        std::string(modelCapabilitiesOf("qwen35moe").prompt_images_message));
}

/**
 * @test DeepSeek-V4 dense TP declares FP32 collectives: an unset precision
 * resolves to fp32 without an explicit flag, and a conflicting explicit
 * precision is rejected at startup. Other models keep the global default.
 */
TEST(DeepSeekV4TopologyAdmission, DenseCollectivePrecisionComesFromTheCapabilityRecord)
{
    const auto directory = test::deepSeekV4MetadataFixture(512,
        {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
    const PlanningModelMetadata model(ModelMemoryProfile::fromGGUF(directory), 3);
    ExecutionPlanBuilder builder;
    const auto cluster = inventory(1, 2);
    const std::vector<std::string> tp{"--no-mtp", "--expert-tier",
        "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded",
        "--moe-continuation-dense-policy", "tensor-parallel", "--moe-residency-maintenance", "off"};
    const auto resolved = ResolvedRankOrchestration::resolve(parse(tp), model, cluster, builder, 0);
    EXPECT_EQ(resolved.config().tp_allreduce_precision_override, "fp32");
    EXPECT_TRUE(resolved.rankPlan().runtime.retained_local_tp_assignment);

    auto conflicting = tp;
    conflicting.insert(conflicting.end(), {"--tp-allreduce-precision", "fp16"});
    EXPECT_EQ(rejection([&] { (void)ResolvedRankOrchestration::resolve(parse(conflicting), model, cluster, builder, 0); }),
        "DeepSeek V4: dense TP collectives are FP32; --tp-allreduce-precision fp16 is not admitted");

    OrchestrationConfig other;
    ModelMemoryProfile qwen;
    qwen.architecture = "qwen35moe";
    resolveModelCollectiveStartupPolicy(other, qwen);
    EXPECT_TRUE(other.tp_allreduce_precision_override.empty());
}

namespace
{
/** @return @p cluster with every rank-0 CUDA card observed at compute capability @p major.@p minor. */
ClusterInventory withCUDACapability(ClusterInventory cluster, int major, int minor)
{
    for (auto &gpu : cluster.ranks.front().gpus)
        if (gpu.type == DeviceType::CUDA)
        {
            gpu.compute_capability_major = major;
            gpu.compute_capability_minor = minor;
        }
    return cluster;
}
} // namespace

/**
 * @test A Hopper (9.0) CUDA participant is admitted only by a binary that
 * contains the sm_90a members; otherwise admission rejects it with the build
 * diagnostic instead of running the original chain. Ampere stays admitted,
 * and a model without the requirement is unaffected (negative control).
 */
TEST(DeepSeekV4TopologyAdmission, HopperDeviceRequiresCompiledSplitMembers)
{
    using deepseek4::deepSeekV4DeviceAdmittedByBuild;
    static_assert(!deepSeekV4DeviceAdmittedByBuild(false, 9, 0));
    static_assert(deepSeekV4DeviceAdmittedByBuild(true, 9, 0));
    static_assert(deepSeekV4DeviceAdmittedByBuild(false, 8, 6));
    static_assert(deepSeekV4DeviceAdmittedByBuild(false, 12, 1));
    static_assert(modelCapabilitiesOf("qwen35moe").admitsCUDACapability(9, 0));

    const std::string expected = deepseek4::kDeepSeekV4HopperSplitMissing.data();
    ExecutionPlanBuilder builder;
    const std::vector<std::vector<std::string>> cases{
        {"--no-mtp", "--device", "cuda:0"},
        {"--no-mtp", "--expert-tier", "continuation=cpu:7;priority=0", "--expert-tier", "gpu=cuda:0;priority=10"},
    };
    for (const auto &arguments : cases)
    {
        std::string label;
        for (const auto &argument : arguments) label += argument + " ";
        SCOPED_TRACE(label);
        const auto config = parse(arguments);
        const auto hopper = withCUDACapability(inventory(1, 1), 9, 0);
        const auto ampere = withCUDACapability(inventory(1, 1), 8, 6);
        const auto verdict = rejection([&] {
            (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(), hopper, builder, 0);
        });
        if (deepseek4::kDeepSeekV4HopperSplitCompiled)
            EXPECT_NE(verdict, expected);
        else
            EXPECT_EQ(verdict, expected);
        EXPECT_NE(rejection([&] { (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(), ampere, builder, 0); }),
            expected);
        EXPECT_NE(rejection([&] { (void)ResolvedRankOrchestration::resolve(config, deepSeekV4Metadata(false), hopper, builder, 0); }),
            expected);
    }
}

/** @test Automatic search never proposes a Hopper card this binary cannot serve for DeepSeek-V4. */
TEST(DeepSeekV4TopologyAdmission, AutomaticCandidatesExcludeUnservableHopperCards)
{
    const auto cluster = withCUDACapability(inventory(1, 1), 9, 0);
    OrchestrationConfig request;
    request.mtp.enabled = false;
    request.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CUDA, DeviceType::CPU};
    request.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{
        OrchestrationStrategy::SingleDevice, OrchestrationStrategy::ExpertOverlay};
    const auto usesCUDA = [](const OrchestrationConfig &config) {
        auto text = serializeOrchestrationConfig(config);
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text.find("cuda") != std::string::npos;
    };
    std::size_t control = 0, deepseek = 0, deepseekCUDA = 0;
    visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(false), cluster,
        [&](auto candidate) { control += usesCUDA(candidate.config); });
    visitAutomaticOrchestrationCandidates(request, deepSeekV4Metadata(), cluster, [&](auto candidate) {
        ++deepseek;
        deepseekCUDA += usesCUDA(candidate.config);
    });
    EXPECT_GT(control, 0u) << "control: the search space contains CUDA placements";
    EXPECT_GT(deepseek, 0u);
    if (deepseek4::kDeepSeekV4HopperSplitCompiled)
        EXPECT_GT(deepseekCUDA, 0u);
    else
        EXPECT_EQ(deepseekCUDA, 0u);
}
