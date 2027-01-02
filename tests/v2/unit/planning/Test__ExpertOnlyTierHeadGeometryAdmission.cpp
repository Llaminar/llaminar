/**
 * @file Test__ExpertOnlyTierHeadGeometryAdmission.cpp
 * @brief Device-free regressions: dense head-partition rules never apply to expert-only overlay tiers.
 *
 * ExpertOverlay installation copies every tier into domain_definitions.
 * TPPPValidator::validateNamedDomains applied the uniform cross-rank dense-TP
 * rules (n_kv_heads and n_heads divisible by the domain width) to each of
 * them, including tiers that own only routed experts and therefore no
 * attention heads. Valid placements were rejected, for example DeepSeek-V4
 * (one MQA latent, n_kv_heads = 1) with a CPU tier over two NUMA ranks, or a
 * Qwen-style model with two KV heads and a three-NUMA CPU tier, while
 * automatic planning still proposed exactly those candidates.
 *
 * Each test runs the real parser/compiler on observed inventory fixtures and
 * proves, as a negative control, that the original per-domain rule rejects
 * the canonical configuration. Dense owners keep the rule: a multi-rank
 * continuation with indivisible heads still fails.
 */
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "config/TPPPValidator.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "planning/AutomaticOrchestrationCandidates.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"
#include "../../mocks/MockModelContext.h"

#include <gtest/gtest.h>
#include "utils/SyntheticPlanningFixtureRegistration.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{
/** @brief Model families covered: DeepSeek-V4 MQA and a two-KV-head Qwen MoE. */
struct Family
{
    const char *architecture;
    int heads;
    int kv_heads;
};
constexpr Family kDeepSeekV4{"deepseek4", 64, 1};
constexpr Family kQwen35MoE{test::kTestSyntheticMoEArch.data(), 32, 2};

/** @return Four-layer MoE planning identity of @p family, without MTP layers or tensor payloads. */
PlanningModelMetadata metadata(const Family &family)
{
    test::ensureSyntheticPlanningFixtureArchitecturesRegistered();
    ModelMemoryProfile profile;
    profile.architecture = family.architecture;
    profile.n_layers = 4;
    profile.d_model = 512;
    profile.d_ff = 1536;
    profile.n_heads = family.heads;
    profile.n_kv_heads = family.kv_heads;
    profile.head_dim = 512 / family.heads;
    profile.vocab_size = 320;
    profile.max_seq_len = 8192;
    profile.expert_count = 32;
    profile.expert_used_count = 6;
    if (std::string(family.architecture) == "deepseek4")
        deepseek4::setMemoryGeometry(profile, DeepSeekV4MemoryGeometry{4, 512, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 32, 6,
                                                       2, 1, 64});
    return PlanningModelMetadata(std::move(profile), 4);
}

/** @return Loaded-model view consumed by TPPPValidator. */
auto model(const Family &family)
{
    test::ensureSyntheticPlanningFixtureArchitecturesRegistered();
    return test::MockModelContextBuilder().setArchitecture(family.architecture).setBlockCount(4)
        .setEmbeddingLength(512).setHeadCount(family.heads).setHeadCountKV(family.kv_heads)
        .setFeedForwardLength(1536).setVocabSize(320).build();
}

/** @brief Every directed peer edge is observed as unavailable. */
void declareNoPeerTopology(ClusterInventory &cluster)
{
    for (auto &rank : cluster.ranks)
    {
        const auto count = std::count_if(rank.gpus.begin(), rank.gpus.end(),
            [](const auto &gpu) { return gpu.type == DeviceType::CUDA; });
        rank.p2p_cuda_count = static_cast<int>(count);
        rank.p2p_cuda.assign(static_cast<std::size_t>(count * count), false);
        rank.p2p_rocm_count = 0;
        rank.p2p_rocm.clear();
    }
}

/** @return One host, one rank per NUMA node (7, 4, 1, ...); rank 0 owns @p cuda cards on NUMA 7. */
ClusterInventory inventory(int ranks, int cuda)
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
    for (int ordinal = 0; ordinal < cuda; ++ordinal)
    {
        DeviceInfo gpu;
        gpu.type = DeviceType::CUDA;
        gpu.local_device_id = ordinal;
        gpu.numa_node = 7;
        gpu.uuid = "cuda" + std::to_string(ordinal);
        gpu.name = "NVIDIA GeForce RTX 3090";
        gpu.compute_units = 82;
        cluster.ranks.front().gpus.push_back(std::move(gpu));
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

/** @brief The per-domain rule before this fix: every non-rank-local named domain needed divisible heads. */
bool originalNamedDomainRuleRejects(const OrchestrationConfig &config, const Family &family)
{
    return std::any_of(config.domain_definitions.begin(), config.domain_definitions.end(), [&](const auto &domain) {
        const int width = static_cast<int>(domain.devices.size());
        return domain.scope != TPScope::RANK_LOCAL && width > 0 &&
               (family.kv_heads % width != 0 || family.heads % width != 0);
    });
}

/** @return Comma-separated CPU endpoints of NUMA nodes 7, 4, 1, ... */
std::string cpuTier(int width)
{
    std::string members;
    for (int index = 0; index < width; ++index)
        members += (index ? ",cpu:" : "cpu:") + std::to_string(7 - index * 3);
    return members;
}
} // namespace

/** @test A one-device continuation with a multi-NUMA CPU expert tier is admitted on every rank. */
TEST(ExpertOnlyTierHeadGeometryAdmission, CrossRankCPUExpertTiersAreAdmittedForAnyKVHeadCount)
{
    // DeepSeek-V4 (kv 1) with a 2-NUMA tier; Qwen (kv 2) with a 3-NUMA tier.
    for (const auto &[family, width] : {std::pair{kDeepSeekV4, 2}, std::pair{kQwen35MoE, 3}})
    {
        SCOPED_TRACE(::testing::Message() << family.architecture << " tier width=" << width);
        const auto cluster = inventory(width, 1);
        const auto requested = parse({"--no-mtp", "--expert-tier", "accelerator=cuda:0;priority=0",
                                      "--expert-tier", "capacity=" + cpuTier(width) + ";priority=10"});
        const auto loaded = model(family);
        for (int rank = 0; rank < width; ++rank)
        {
            ExecutionPlanBuilder builder;
            const auto resolved = ResolvedRankOrchestration::resolve(requested, metadata(family), cluster, builder, rank);
            const auto &canonical = resolved.config();
            EXPECT_TRUE(originalNamedDomainRuleRejects(canonical, family))
                << "negative control: the original rule rejected this tier";
            const auto result = TPPPValidator::validate(canonical, *loaded);
            EXPECT_TRUE(result.valid) << "rank " << rank << ": " << result.toString();
        }
    }
}

/** @test Dense owners keep the head rule: a three-rank CPU continuation with two KV heads fails. */
TEST(ExpertOnlyTierHeadGeometryAdmission, MultiRankContinuationWithIndivisibleHeadsStillFails)
{
    const auto cluster = inventory(3, 0);
    const auto requested = parse({"--no-mtp", "--expert-tier", "compute=" + cpuTier(3) + ";priority=0"});
    const auto loaded = model(kQwen35MoE);
    ExecutionPlanBuilder builder;
    const auto resolved = ResolvedRankOrchestration::resolve(requested, metadata(kQwen35MoE), cluster, builder, 0);
    const auto result = TPPPValidator::validate(resolved.config(), *loaded);
    EXPECT_FALSE(result.valid);
    EXPECT_TRUE(std::any_of(result.errors.begin(), result.errors.end(), [](const std::string &error) {
        return error.find("n_kv_heads=2 is not divisible by 3") != std::string::npos;
    })) << result.toString();
}

/**
 * @test Auto and validation agree on one-device-continuation overlays with multi-NUMA CPU tiers.
 *
 * Automatic search proposed these candidates although validation rejected
 * them. Every such proposal must now resolve and validate on every rank.
 */
TEST(ExpertOnlyTierHeadGeometryAdmission, AutomaticCPUTierCandidatesAreAdmitted)
{
    for (const auto &[family, ranks] : {std::pair{kDeepSeekV4, 2}, std::pair{kQwen35MoE, 3}})
    {
        SCOPED_TRACE(::testing::Message() << family.architecture << " ranks=" << ranks);
        const auto cluster = inventory(ranks, 1);
        const auto loaded = model(family);
        OrchestrationConfig request;
        request.mtp.enabled = false;
        request.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CUDA, DeviceType::CPU};
        request.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{
            OrchestrationStrategy::ExpertOverlay};
        std::size_t wide_cpu_tiers = 0;
        visitAutomaticOrchestrationCandidates(request, metadata(family), cluster, [&](auto candidate) {
            ASSERT_TRUE(candidate.config.moe_routed_expert_plan);
            const auto &plan = *candidate.config.moe_routed_expert_plan;
            const auto continuation = std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.continuation_domain; });
            ASSERT_NE(continuation, plan.domains.end());
            if (continuation->participants.size() != 1) return; // dense TP rules govern these
            for (const auto &domain : plan.domains)
                wide_cpu_tiers += domain.name != plan.continuation_domain && domain.participants.size() > 1 &&
                                  domain.participants.front().isCPU();
            SCOPED_TRACE(serializeOrchestrationConfig(candidate.config));
            for (int rank = 0; rank < candidate.membership.inventory().world_size; ++rank)
            {
                ExecutionPlanBuilder builder;
                const auto resolved = ResolvedRankOrchestration::resolve(candidate.config, metadata(family),
                    candidate.membership.inventory(), builder, rank);
                const auto result = TPPPValidator::validate(resolved.config(), *loaded);
                EXPECT_TRUE(result.valid) << "rank " << rank << ": " << result.toString();
            }
        });
        EXPECT_GT(wide_cpu_tiers, 0u) << "auto proposes a multi-NUMA CPU expert tier";
    }
}
