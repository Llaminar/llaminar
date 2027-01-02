/**
 * @file Test__DeepSeekV41ModelContract.cpp
 * @brief Device-free schema, graph configuration and admission contracts of deepseek41.
 */
#include "DeepSeekV41MetadataFixture.h"
#include "backends/GlobalDeviceAddress.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/moe/MoEOverlayPhysicalResidencyFabric.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "loaders/WeightIdentity.h"
#include "models/GraphTypes.h"
#include "models/ModelCapabilities.h"
#include "models/common/RoutedExpertActivation.h"
#include "models/deepseek41/DeepSeekV41Config.h"
#include "models/deepseek41/DeepSeekV41GraphConfigBuilder.h"
#include "models/deepseek41/DeepSeekV41Schema.h"
#include "planning/AutomaticOrchestrationCandidates.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <set>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
/** @return The message of the std::invalid_argument that @p action throws, or empty. */
template <class Action> std::string rejection(Action action)
{
    try { action(); }
    catch (const std::invalid_argument &error) { return error.what(); }
    return {};
}

/** @brief One rank with two CPU sockets, or with one socket and one card of each GPU backend. */
/** @param cards Three CUDA cards on one NUMA node beside one ROCm card, or none. */
ClusterInventory inventory(bool cards)
{
    ClusterInventory cluster;
    cluster.world_size = 1;
    RankInventory rank;
    rank.rank = rank.local_rank = rank.node_id = 0;
    rank.hostname = "node";
    rank.numa_nodes = 2;
    rank.cpu.numa_node = cards ? 0 : -1;
    rank.cpu_cores = rank.cpu_worker_threads = 8;
    for (const int socket : {0, 1})
        if (!cards) rank.cpu_socket_info.emplace_back().numa_node = socket;
    for (const auto &[backend, ordinal] : {std::pair{DeviceType::CUDA, 0}, {DeviceType::CUDA, 1}, {DeviceType::CUDA, 2}, {DeviceType::ROCm, 0}})
    {
        if (!cards) break;
        DeviceInfo card;
        card.type = backend;
        card.local_device_id = ordinal;
        card.numa_node = 0;
        card.uuid = deviceTypeToString(backend) + std::to_string(ordinal);
        rank.gpus.push_back(card);
    }
    rank.p2p_cuda_count = cards ? 3 : 0;
    rank.p2p_rocm_count = cards;
    rank.p2p_cuda.assign(cards ? 9 : 0, true);
    rank.p2p_rocm.assign(cards, false);
    cluster.ranks.push_back(rank);
    cluster.buildNodeAggregations();
    return cluster;
}
} // namespace

TEST(DeepSeekV41ModelContract, SchemaNamesEveryTensorOfTheDirectoryOnce)
{
    const DeepSeekV41SchemaFactory schema;
    const auto suffixes = schema.layerWeightSuffixes();
    const std::set<std::string> known(suffixes.begin(), suffixes.end());
    EXPECT_EQ(known.size(), suffixes.size());
    const auto model = deepSeekV41MetadataFixture();
    for (const auto &tensor : model.tensors)
    {
        if (!tensor.name.starts_with("blk.")) continue;
        EXPECT_TRUE(known.contains(tensor.name.substr(tensor.name.find('.', 4) + 1))) << tensor.name;
    }
    // A role that some layer lacks must be optional; a role that every layer has must not be.
    for (const auto &suffix : suffixes)
    {
        const auto owners = std::ranges::count_if(model.tensors, [&](const auto &t) { return t.name.starts_with("blk.") && t.name.ends_with("." + suffix); });
        if (owners < 10) EXPECT_TRUE(schema.isWeightOptional("blk.0." + suffix)) << suffix;
        else if (!suffix.ends_with("_exps.weight")) EXPECT_FALSE(schema.isWeightOptional("blk.0." + suffix)) << suffix;
    }
}

/** @brief Cards cut the query, the sinks and the grouped output; what makes stored state or a shortlist is whole on every card. */
TEST(DeepSeekV41ModelContract, OnlyGroupedAttentionSharedAndRoutedExpertsAreCut)
{
    const auto sharding = DeepSeekV41SchemaFactory{}.getWeightShardingConfig();
    for (const auto &suffix : DeepSeekV41SchemaFactory{}.layerWeightSuffixes())
    {
        const bool expert = suffix.ends_with("_exps.weight"), shared = suffix.ends_with("_shexp.weight");
        const auto mode = sharding.getMode("blk.3." + suffix);
        if (expert) EXPECT_EQ(mode, WeightShardingMode::ExpertIdApportioned) << suffix;
        else if (suffix == "attn_q_b.weight" || suffix == "attn_sinks.weight" || suffix == "attn_output_a.weight") EXPECT_EQ(mode, WeightShardingMode::ColumnParallel) << suffix;
        else if (suffix == "attn_output_b.weight") EXPECT_EQ(mode, WeightShardingMode::InputParallel) << suffix;
        else if (!shared) EXPECT_EQ(mode, WeightShardingMode::Replicate) << suffix;
    }
    EXPECT_TRUE(isImmutableFP32WeightRole(inferWeightRole("blk.1.engram_gate.weight")));
    EXPECT_TRUE(isFlashNextProjectionRole(inferWeightRole("blk.1.engram_kv.weight")));
    EXPECT_EQ(inferWeightRole("per_layer_token_embd.weight"), WeightRole::ImmutableRowTable);
}

TEST(DeepSeekV41ModelContract, ConfigBuilderPublishesTheDirectory)
{
    GraphConfig config;
    DeepSeekV41GraphConfigBuilder::populateFromDirectory(deepSeekV41MetadataFixture(), config);
    ASSERT_TRUE(config.deepseek_v41);
    EXPECT_EQ(config.n_layers, 10);
    EXPECT_EQ(config.d_model, 64);
    EXPECT_EQ(config.residualWidth(), 256);
    EXPECT_EQ(config.n_kv_heads, 1);
    EXPECT_EQ(config.moe.num_experts, 6);
    EXPECT_EQ(config.moe.top_k, 2);
    EXPECT_FALSE(config.moe.shared_expert_gate);
    EXPECT_TRUE(config.usesResidualTrunk());
    EXPECT_TRUE(config.row_exact_arithmetic);
    EXPECT_TRUE(config.usesMTPGroupedDecodeEquivalentRows());
    EXPECT_EQ(config.attention_state_owner, AttentionStateOwner::ModelBanks);
    config.d_model = 65;
    EXPECT_THROW((void)config.residualWidth(), std::invalid_argument);

    GraphConfig stage;
    stage.pp_layer_offset = 4;
    EXPECT_EQ(rejection([&] { DeepSeekV41GraphConfigBuilder::populateFromDirectory(deepSeekV41MetadataFixture(), stage); }),
              modelCapabilitiesOf(kDeepSeekV41Architecture).pipeline_parallel_message);
}

/** @brief Automatic storage means RAM for this model; a file-backed table must be asked for. */
/** @brief A runner that holds only the file asks the registered model for the operand limit; a model without one gets plain SwiGLU. */
TEST(DeepSeekV41ModelContract, RegistryNamesTheOperandLimitOfTheExperts)
{
    auto model = deepSeekV41MetadataFixture();
    EXPECT_EQ(routedExpertSwiGLU(model, 3).operandLimit(), 10.f);
    model.architecture = "another";
    EXPECT_EQ(routedExpertSwiGLU(model, 3).operandLimit(), ExpertSwiGLUActivationPolicy{}.operandLimit());
}

/** @brief The placement service asks the registered model how to share out the experts; a model without an own rule keeps the even split. */
TEST(DeepSeekV41ModelContract, RegistryNamesTheExpertSharesOfTheLayers)
{
    auto model = deepSeekV41MetadataFixture();
    std::vector<int> shares;
    for (const auto &layer : buildMoEOverlayLayerWeightManifestFromGGUF(model, 10, 6)) shares.push_back(layer.automatic_fill_share);
    EXPECT_EQ(shares, (std::vector<int>{2, 2, 2, 2, 1, 1, 1, 1, 1, 1})) << "the last KV source is layer 4";
    model.architecture = "another";
    for (const auto &layer : buildMoEOverlayLayerWeightManifestFromGGUF(model, 10, 6)) EXPECT_EQ(layer.automatic_fill_share, 1);
}

TEST(DeepSeekV41ModelContract, EngramTableStaysInRAMUnlessAMappingIsRequested)
{
    const PlanningModelMetadata metadata(ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture()), 10);
    ExecutionPlanBuilder builder;
    const auto cluster = inventory(true);
    const auto storage = [&](std::vector<std::string> arguments) {
        arguments.insert(arguments.begin(), {"llaminar2", "-m", "tiny.gguf", "--device", "cpu:0", "--no-prefix-cache"});
        std::vector<char *> argv;
        for (auto &argument : arguments) argv.push_back(argument.data());
        const auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        return ResolvedRankOrchestration::resolve(config, metadata, cluster, builder, 0).rankPlan().runtime.ngram_table_policy.storage;
    };
    EXPECT_EQ(storage({}), ImmutableRowStoragePreference::RAM);
    EXPECT_EQ(storage({"--ngram-storage", "auto"}), ImmutableRowStoragePreference::RAM);
    EXPECT_EQ(storage({"--ngram-storage", "mmap"}), ImmutableRowStoragePreference::MemoryMapped);
}

/** @brief Conversations are kept on the devices unless another storage is asked for by name, and the option belongs to this model alone. */
TEST(DeepSeekV41ModelContract, PrefixCacheKeepsConversationsOnTheDevices)
{
    const PlanningModelMetadata metadata(ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture()), 10);
    ExecutionPlanBuilder builder;
    const auto cluster = inventory(true);
    const auto prefix = [&](std::vector<std::string> arguments) {
        arguments.insert(arguments.begin(), {"llaminar2", "-m", "tiny.gguf", "--device", "cuda:0"});
        std::vector<char *> argv;
        for (auto &argument : arguments) argv.push_back(argument.data());
        const auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        return ResolvedRankOrchestration::resolve(config, metadata, cluster, builder, 0).rankPlan().runtime.prefix_cache;
    };
    for (const auto &arguments : std::vector<std::vector<std::string>>{{}, {"--prefix-cache"}, {"--prefix-cache-storage", "device"}})
    {
        const auto chosen = prefix(arguments);
        EXPECT_TRUE(chosen.enabled);
        EXPECT_EQ(chosen.storage_mode, PrefixCacheStorageMode::Device);
        EXPECT_EQ(chosen.slots, 5);
    }
    EXPECT_EQ(prefix({"--prefix-cache-slots", "7"}).slots, 7);
    // No slot is no cache, in every order of the options.
    for (const auto &arguments : std::vector<std::vector<std::string>>{{"--prefix-cache-slots", "0"}, {"--prefix-cache-slots", "0", "--prefix-cache"}, {"--prefix-cache", "--prefix-cache-slots", "0"}})
        EXPECT_FALSE(prefix(arguments).enabled) << arguments.front();
    for (const char *const yaml : {"prefix_cache:\n  slots: 0\n  enabled: true\n", "prefix_cache:\n  enabled: true\n  slots: 0\n"})
    {
        auto config = OrchestrationConfigParser{}.parseYamlString(yaml);
        ModelMemoryProfile model;
        model.architecture = kDeepSeekV41Architecture;
        resolveModelPlacementStartupPolicy(config, model);
        EXPECT_FALSE(config.prefix_cache.enabled) << yaml;
    }
    EXPECT_FALSE(prefix({"--no-prefix-cache"}).enabled);
    for (const char *const storage : {"ram", "disk", "tiered"})
        EXPECT_EQ(rejection([&] { (void)prefix({"--prefix-cache-storage", storage}); }), modelCapabilitiesOf(kDeepSeekV41Architecture).prefix_slots_message) << storage;
    EXPECT_NO_THROW((void)prefix({"--prefix-cache-storage", "ram", "--no-prefix-cache"}));
    EXPECT_NE(rejection([&] { (void)prefix({"--prefix-cache-slots", "65"}); }).find("at most 64"), std::string::npos);
    EXPECT_NE(rejection([&] { (void)prefix({"--prefix-cache-slots", "-1"}); }), "");
    OrchestrationConfig other;
    ModelMemoryProfile qwen;
    qwen.architecture = "qwen4exp";
    EXPECT_NO_THROW(resolveModelPlacementStartupPolicy(other, qwen));
    EXPECT_FALSE(other.prefix_cache.slots);
    EXPECT_EQ(other.prefix_cache.storage_mode, PrefixCacheStorageMode::Tiered);
    other.prefix_cache.slots = 2;
    EXPECT_NE(rejection([&] { resolveModelPlacementStartupPolicy(other, qwen); }).find("--prefix-cache-slots"), std::string::npos);
}

/** @brief Such an assignment aligns a prompt to windows, and a saved conversation cannot be shortened to one. */
TEST(DeepSeekV41ModelContract, RowsOfAnExpertGoToItsOwnerOnly)
{
    std::vector<std::string> arguments{"llaminar2", "-m", "tiny.gguf", "--expert-tier", "cards=cuda:0,cuda:1;priority=0", "--expert-tier", "memory=cpu:0;priority=10"};
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    const auto admitted = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    ModelMemoryProfile model;
    for (const auto policy : {&RoutedExpertDomain::routed_prefill_assignment_policy, &RoutedExpertDomain::routed_decode_assignment_policy})
    {
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(*admitted.moe_routed_expert_plan);
        plan->domains.front().*policy = RoutedExpertAssignmentPolicy::LeastLoadedResident;
        for (const auto architecture : {kDeepSeekV41Architecture, kDeepSeekV4Architecture})
        {
            auto config = admitted;
            config.moe_routed_expert_plan = plan;
            model.architecture = architecture;
            const auto refused = rejection([&] { resolveModelPlacementStartupPolicy(config, model); });
            EXPECT_EQ(refused == modelCapabilitiesOf(kDeepSeekV41Architecture).reassigned_routed_rows_message, architecture == kDeepSeekV41Architecture) << refused;
        }
    }
}

/** @brief A refused candidate ends the search, so an automatic start must not propose experts on an SSD. Its collectives stay FP32 on CPUs, too. */
TEST(DeepSeekV41ModelContract, AutomaticPlanningProposesOnlyWhatTheModelAdmits)
{
    const PlanningModelMetadata metadata(ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture()), 10);
    OrchestrationConfig request;
    request.automatic_planning.only_backends = {DeviceType::CPU};
    ASSERT_EQ(request.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Automatic);
    const auto cluster = inventory(true);
    int proposed = 0;
    visitAutomaticOrchestrationCandidates(request, metadata, cluster, [&](AutomaticOrchestrationCandidate candidate) {
        ++proposed;
        ExecutionPlanBuilder builder;
        const auto plan = ResolvedRankOrchestration::resolve(candidate.config, metadata, candidate.membership.inventory(), builder, 0).rankPlan();
        EXPECT_FALSE(plan.runtime.moe_expert_storage_policy.enabled());
        EXPECT_EQ(plan.runtime.tp_allreduce_precision_override, "fp32");
    });
    EXPECT_GE(proposed, 1);
    request.tp_allreduce_precision_override = "fp16";
    EXPECT_NE(rejection([&] { resolveModelCollectiveStartupPolicy(request, metadata.memoryProfile(), true); }), "");
}

TEST(DeepSeekV41ModelContract, AdmitsCardsWithCPUExpertsAndNamesEveryOtherRequest)
{
    constexpr auto caps = modelCapabilitiesOf(kDeepSeekV41Architecture);
    static_assert(caps.compute.cpu && caps.compute.cuda && !caps.compute.rocm && caps.prefill_in_chunks);
    static_assert(caps.participants == ModelParticipants::CardsWithCPUExperts && !caps.several_requests && !caps.pipeline_parallel && !caps.learned_mtp);
    static_assert(!caps.dspark.any() && !caps.nextn.any() && !caps.prompt_images.any());
    static_assert(!caps.packed_cpu_kv && !caps.paged_gpu_kv && !caps.paged_gpu_group && !caps.paged_gpu_predictor);
    static_assert(modelCapabilitiesOf("qwen4exp").routed_expert_ssd_storage && !modelCapabilitiesOf("qwen4exp").row_table_whole_on_host);
    static_assert(modelCapabilitiesOf("qwen4exp").participants == ModelParticipants::Any && modelCapabilitiesOf(kDeepSeekV4Architecture).participants == ModelParticipants::Any);
    const PlanningModelMetadata metadata(ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture()), 10);
    ExecutionPlanBuilder builder;
    const auto verdict = [&](std::vector<std::string> arguments, bool cards = true) {
        const auto cluster = inventory(cards);
        arguments.insert(arguments.begin(), {"llaminar2", "-m", "tiny.gguf"});
        if (std::ranges::find(arguments, "--prefix-cache-storage") == arguments.end()) arguments.push_back("--no-prefix-cache");
        std::vector<char *> argv;
        for (auto &argument : arguments) argv.push_back(argument.data());
        const auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        return rejection([&] { (void)ResolvedRankOrchestration::resolve(config, metadata, cluster, builder, 0); });
    };
    EXPECT_EQ(verdict({"--device", "cpu:0"}), "");
    EXPECT_EQ(verdict({"--device", "cpu:0", "--prefix-cache-storage", "ram"}), caps.prefix_slots_message);
    EXPECT_EQ(verdict({"--device", "cpu:0", "--moe-expert-storage", "resident"}), "");
    EXPECT_EQ(verdict({"--device", "cpu:0", "--moe-expert-storage", "ssd"}), caps.routed_expert_storage_message);
    EXPECT_EQ(verdict({"--device", "cpu:0", "--ngram-storage", "vram"}), caps.row_table_storage_message);
    EXPECT_EQ(verdict({"--device", "cpu:0", "--ngram-storage", "host-adaptive-ram-ssd", "--ngram-cache-max-rows", "1024", "--ngram-cache-bytes", "1048576"}), caps.row_table_storage_message);
    EXPECT_EQ(verdict({"--device", "cuda:0"}), "");
    EXPECT_EQ(verdict({"--device", "cuda:0", "--prefix-cache-storage", "ram"}), caps.prefix_slots_message);
    EXPECT_EQ(verdict({"--device", "cuda:0", "--ngram-storage", "vram"}), caps.row_table_storage_message);
    // Fixed head shards are admitted in VRAM and, on CPUs, in RAM. V4.1 refuses both.
    EXPECT_EQ(verdict({"--device", "cuda:0", "--ngram-storage", "vram", "--ngram-distribution", "fixed-head-sharded"}), caps.row_table_storage_message);
    for (const std::string device : {"cuda:0", "cpu:0"})
        EXPECT_EQ(verdict({"--device", device, "--ngram-storage", "ram", "--ngram-distribution", "fixed-head-sharded"}), "deepseek41: the n-gram table stays whole; remove --ngram-distribution fixed-head-sharded");
    EXPECT_EQ(verdict({"--device", "cuda:0", "--parallel", "2", "--serve"}), caps.single_request_message);
    EXPECT_EQ(verdict({"--device", "rocm:0"}), caps.unsupported_backend_message);
    EXPECT_EQ(verdict({"--device", "cpu:0", "--mmproj", "/nonexistent.gguf"}), caps.prompt_images_message);
    const std::vector<std::string> still{"--moe-residency-maintenance", "off"};
    const auto tiers = [&](const std::string &first, const std::string &second, std::vector<std::string> more, bool cards = true) {
        more.insert(more.end(), {"--expert-tier", "first=" + first + ";priority=0", "--expert-tier", "second=" + second + ";priority=10"});
        return verdict(more, cards);
    };
    EXPECT_EQ(tiers("cuda:0", "cpu:0", still), "");
    EXPECT_EQ(tiers("cuda:0", "cpu:0", {}), caps.moving_routed_experts_message);
    EXPECT_EQ(tiers("cuda:0", "cpu:0", {"--moe-residency-maintenance", "dynamic"}), caps.moving_routed_experts_message);
    const std::vector<std::string> observe{"--moe-residency-maintenance", "observe"};
    EXPECT_EQ(tiers("cuda:0", "cpu:0", observe), "") << "observing routes moves no expert";
    EXPECT_EQ(tiers("cuda:0,cuda:1", "cpu:0", observe), "");
    EXPECT_EQ(verdict({"--device", "cuda:0", "--moe-residency-maintenance", "observe"}), caps.observed_routes_message);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    EXPECT_EQ(verdict({"--device", "cuda:0", "--moe-residency-maintenance", "dynamic"}), "");
    const auto log = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("without an --expert-tier no expert can move; --moe-residency-maintenance dynamic is off"), std::string::npos) << log;
    EXPECT_EQ(tiers("cuda:0", "cpu:0;expert_compute=tensor-sharded", still), caps.sharded_routed_experts_message);
    EXPECT_EQ(tiers("cuda:0,cuda:1", "cpu:0", still), "");
    EXPECT_EQ(verdict({"--expert-tier", "cards=cuda:0,cuda:1;priority=0", "--moe-residency-maintenance", "off"}), "");
    EXPECT_EQ(verdict({"--tp-devices", "cuda:0,cuda:1", "--moe-residency-maintenance", "off"}), caps.participants_message);
    EXPECT_NE(tiers("cuda:0,cuda:1,cuda:2", "cpu:0", still).find("one or 2 cards can compute the dense layers, not 3"), std::string::npos);
    EXPECT_EQ(tiers("cpu:0", "cuda:0", still), caps.participants_message);
    EXPECT_EQ(tiers("cpu:0", "cpu:1", still, false), caps.participants_message);
    EXPECT_EQ(verdict({"--tp-devices", "cpu:0,cpu:1"}, false), caps.participants_message);
    EXPECT_EQ(verdict({"--device", "cpu:0", "--parallel", "2", "--serve"}), caps.single_request_message);
}
