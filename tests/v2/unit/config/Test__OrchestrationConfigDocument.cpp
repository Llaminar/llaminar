/**
 * @file Test__OrchestrationConfigDocument.cpp
 * @brief Device-free round-trip and hostile-input proofs for plan configuration.
 *
 * Exercise the same value codec used by public --config, not a test-owned YAML
 * projection. No model, MPI session, accelerator, or memory admission is needed.
 * Documents retain policy intent and exact topology; they are not certificates.
 * Saved selection preserves the discovery order without redefining physical
 * CPU/GPU identities or allocating an execution communicator in the parser.
 * Compact routed stage plans preserve their global layer origin through the
 * same codec, including terminal MTP rows and nonzero pipeline offsets.
 * Additive local-hot-cache and pipeline-width hints may be absent; omission
 * must reproduce their exact null-intent document. All original fields remain
 * mandatory, including the surrounding placement and automatic-search policy.
 */
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "config/ConfigValidator.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/runner/OrchestrationRunner.h"
#include <algorithm>
#include <array>
#include "utils/DebugEnv.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <unistd.h>

using namespace llaminar2;

namespace
{
    using Json = nlohmann::json;

    /** @brief Restore the inherited process policy after parser publication tests. */
    class StartupEnvironment final
    {
    public:
        /** @brief Save both environment-backed production startup inputs. */
        StartupEnvironment()
        {
            for (const auto *key : {"LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES", "LLAMINAR_DETERMINISTIC"})
                saved.emplace_back(key, std::getenv(key) ? std::optional<std::string>{std::getenv(key)} : std::nullopt);
        }
        /** @brief Restore both environ and the already-read kernel-policy snapshot. */
        ~StartupEnvironment()
        {
            for (const auto &[key, value] : saved)
                if (value) setenv(key.c_str(), value->c_str(), 1);
                else unsetenv(key.c_str());
            mutableDebugEnv().reload();
        }
        StartupEnvironment(const StartupEnvironment &) = delete;
        StartupEnvironment &operator=(const StartupEnvironment &) = delete;
    private:
        std::vector<std::pair<std::string, std::optional<std::string>>> saved;
    };

    /** @return A rich multi-host input with deliberately non-default policies. */
    OrchestrationConfig example(DeviceType backend)
    {
        OrchestrationConfig config;
        config.model_path = "models/a \"quoted\" model.gguf";
        config.hostfile = "cluster hosts.txt";
        config.planning_mode = OrchestrationPlanningMode::Apply;
        config.mpi_procs = 3;
        config.execution_rank_selection = ExecutionRankSelection({4, 2, 1});
        config.max_seq_len = 32768;
        config.batch_size = 4;
        config.prompt = "line one\nline two\twith unicode: \u00e9";
        config.prompt_was_explicitly_provided = true;
        config.seed = 91;
        config.temperature = 0.61f;
        config.top_p = 0.78f;
        config.n_predict = 384;
        config.kv_cache_precision = "q8_1";
        config.tp_allreduce_precision_override = "bf16";
        config.max_gpu_memory_mb = 12288;
        config.max_cpu_memory_mb = 32768;
        config.prefix_cache.ram_budget_bytes = (1ull << 33) + 64;
        config.prefix_cache.disk_budget_bytes = (1ull << 37) + 128;
        config.prefix_cache.disk_dir = "prefix cache/quoted \"tier\"";
        config.mtp.enabled = true;
        config.mtp.draft_tokens = 15;
        config.mtp.graph_capacity_draft_tokens = 15;
        config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        config.mtp.depth_policy.min_depth = 0;
        config.mtp.depth_policy.max_depth = 15;
        config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
        config.moe_rebalance.migration_transfer_slots = 8;
        config.moe_rebalance.migration_execution_streams = 2;
        config.moe_rebalance.migration_cycles_per_wave = 3;
        config.moe_rebalance.migration_payoff_horizon_tokens = (1ull << 34) + 1;
        config.moe_routed_prefill.llep_alpha_numerator = 5;
        config.moe_routed_prefill.llep_alpha_denominator = 3;

        auto &plan = *(config.moe_routed_expert_plan = std::make_shared<MoERoutedExpertPlacementPlan>());
        plan.enabled = true;
        plan.continuation_domain = "continuation";
        plan.base_model_domain = "continuation";
        plan.shared_expert_domain = "continuation";
        plan.continuation_domain_spec.domain = "continuation";
        plan.continuation_domain_spec.setDensePolicy(DenseParallelPolicy::Replicated);
        plan.continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
        plan.residency_policy = RoutedExpertResidencyPolicy::RoutedTierRebalanced;
        plan.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        plan.replica_cache_capacity.emplace(8, 3);
        RoutedExpertDomain continuation;
        continuation.name = "continuation";
        continuation.scope = ExecutionDomainScope::SINGLE;
        continuation.participants = {{"gpu-host", 1, backend, 0}};
        continuation.world_ranks = {0};
        continuation.owner_rank = 0;
        RoutedExpertDomain remote;
        remote.name = "remote";
        remote.scope = ExecutionDomainScope::GLOBAL;
        remote.backend = CollectiveBackendType::MPI;
        remote.participants = {GlobalDeviceAddress::cpu(0, "cpu-host-a"),
                               GlobalDeviceAddress::cpu(1, "cpu-host-b")};
        remote.world_ranks = {1, 2};
        remote.weights = {0.25f, 0.75f};
        plan.domains = {continuation, remote};
        plan.routed_tiers = {{.name = "preferred", .domain = "continuation", .priority = -5,
                              .memory_budget_bytes = 8ull << 30, .resolved_live_experts_per_layer = {2}},
                             {.name = "remaining", .domain = "remote", .priority = 70,
                              .fallback = true, .resolved_live_experts_per_layer = {2}}};
        plan.placements = {{.layer = 0, .routed_expert_tier = {0, 1, 1, 0}}};
        for (const auto &domain : plan.domains)
            config.domain_definitions.push_back(DomainDefinition::fromExecutionDomainDefinition(domain.toExecutionDomainDefinition()));
        return config;
    }

    /** @brief Own the one temporary file exercised by the public --config route. */
    class ConfigFile final
    {
    public:
        /** @brief Materialize a uniquely owned small document fixture. */
        explicit ConfigFile(const std::string &contents)
        {
            char pattern[] = "/tmp/llaminar-config-document-XXXXXX";
            const int fd = mkstemp(pattern);
            if (fd < 0) throw std::runtime_error("Cannot create configuration fixture");
            close(fd);
            path = pattern;
            std::ofstream output(path);
            output << contents;
            if (!output) throw std::runtime_error("Cannot write configuration fixture");
        }
        /** @brief Remove only the uniquely created fixture. */
        ~ConfigFile() { std::remove(path.c_str()); }
        ConfigFile(const ConfigFile &) = delete;
        ConfigFile &operator=(const ConfigFile &) = delete;
        std::string path;
    };
}

TEST(OrchestrationConfigDocument, DefaultConfigurationRoundTripsExactly)
{
    const auto document = serializeOrchestrationConfig(OrchestrationConfig{});
    EXPECT_EQ(serializeOrchestrationConfig(deserializeOrchestrationConfig(document)), document);
    const auto parsed = OrchestrationConfigParser{}.parseYamlString("\n\t" + document);
    EXPECT_EQ(serializeOrchestrationConfig(parsed), document);
}

TEST(OrchestrationConfigDocument, AllBackendsMovementOwnerAndOptionalMtpPoliciesRoundTrip)
{
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    for (const auto movement : {MoERebalanceRuntimeMode::Off, MoERebalanceRuntimeMode::Observe, MoERebalanceRuntimeMode::Dynamic})
    for (const auto owner : {RoutedExpertOwnerOrder::Ordinal, RoutedExpertOwnerOrder::Random})
    for (const auto rate : {std::optional<double>{}, std::optional<double>{0.3}})
    {
        auto config = example(backend);
        config.moe_rebalance.mode = movement;
        config.moe_routed_expert_plan->owner_order = owner;
        config.mtp.depth_policy.demote_zero_accept_rate = rate;
        const auto text = serializeOrchestrationConfig(config);
        auto decoded = deserializeOrchestrationConfig(text);
        EXPECT_EQ(serializeOrchestrationConfig(decoded), text);
        EXPECT_EQ(decoded.mtp.depth_policy.demote_zero_accept_rate, rate);
        EXPECT_NE(decoded.moe_routed_expert_plan.get(), config.moe_routed_expert_plan.get());
        decoded.moe_routed_expert_plan->routed_tiers[0].priority = -9;
        EXPECT_EQ(config.moe_routed_expert_plan->routed_tiers[0].priority, -5);
    }
}

/** @test Stage documents retain exact compact global layer intervals and expert rows. */
TEST(OrchestrationConfigDocument, PipelineStageOriginAndMtpRowsRoundTrip)
{
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    for (const int expert_count : {4, 8})
    for (const int origin : {0, 32})
    for (const bool mtp : {false, true})
    {
        SCOPED_TRACE(static_cast<int>(backend));
        SCOPED_TRACE(expert_count);
        SCOPED_TRACE(origin);
        SCOPED_TRACE(mtp);
        auto config = example(backend);
        auto &plan = *config.moe_routed_expert_plan;
        plan.first_model_layer = origin;
        plan.placements.clear();
        const int rows = 2 + (mtp && origin != 0 ? 1 : 0);
        for (int row = 0; row < rows; ++row)
            plan.placements.push_back({.layer = origin + row,
                .routed_expert_tier = std::vector<int>(expert_count, 0)});
        plan.initial_layer_order_overrides = {{.layer = origin,
            .expert_ids = {1, 0}}};
        config.mtp.enabled = mtp;
        const auto encoded = serializeOrchestrationConfig(config);
        EXPECT_EQ(Json::parse(encoded)["configuration"]["moe_routed_expert_plan"]["first_model_layer"], origin);
        const auto decoded = deserializeOrchestrationConfig(encoded);
        ASSERT_TRUE(decoded.moe_routed_expert_plan);
        const auto &restored = *decoded.moe_routed_expert_plan;
        EXPECT_EQ(restored.first_model_layer, origin);
        EXPECT_EQ(restored.placementLayerCapacity(2), rows);
        EXPECT_EQ(restored.initial_layer_order_overrides.front().layer, origin);
        EXPECT_EQ(restored.placements.front().layer, origin);
        EXPECT_EQ(restored.placements.back().layer, origin + rows - 1);
        EXPECT_EQ(restored.placements.front().routed_expert_tier.size(), expert_count);
        EXPECT_EQ(serializeOrchestrationConfig(decoded), encoded);
    }
}

/** @test Saved A/B plans retain the physical projection mode independently of movement and MTP. */
TEST(OrchestrationConfigDocument, WholeExpertAndMovableGateUpModesHaveDistinctLosslessIdentity)
{
    for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
    {
        auto whole = example(backend);
        whole.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
        for (auto &domain : whole.moe_routed_expert_plan->domains)
            domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        const auto control = serializeOrchestrationConfig(whole);
        // Decode to create a separate plan owner rather than mutating the
        // shared_ptr-backed source of the whole-expert control.
        auto projected = deserializeOrchestrationConfig(control);
        projected.routed_expert_compute_policy = RoutedExpertComputePolicy::GateUpOwnedDownColumns;
        for (auto &domain : projected.moe_routed_expert_plan->domains)
            domain.routed_compute_policy = RoutedExpertComputePolicy::GateUpOwnedDownColumns;
        const auto candidate = serializeOrchestrationConfig(projected);
        ASSERT_NE(control, candidate);
        const auto restored = deserializeOrchestrationConfig(candidate);
        EXPECT_EQ(restored.routed_expert_compute_policy, RoutedExpertComputePolicy::GateUpOwnedDownColumns);
        for (const auto &domain : restored.moe_routed_expert_plan->domains)
            EXPECT_EQ(domain.routed_compute_policy, RoutedExpertComputePolicy::GateUpOwnedDownColumns);
        EXPECT_EQ(serializeOrchestrationConfig(restored), candidate);
        EXPECT_EQ(serializeOrchestrationConfig(whole), control);
    }
}

TEST(OrchestrationConfigDocument, PublicConfigRoutePreservesApplyAndAllowsExplicitRequestOverrides)
{
    auto config = example(DeviceType::ROCm);
    // A production compiler saves the normalized domain inventory. Raw
    // declarative input can legitimately gain its derived dense-role views.
    ASSERT_TRUE(normalizeMoERoutedExpertPlacementDomains(config).empty());
    const ConfigFile file(serializeOrchestrationConfig(config));
    std::vector<std::string> arguments{"llaminar2", "--config=" + file.path, "--port", "9812"};
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    const auto parsed = OrchestrationConfigParser{}.parseArgs(argv.size(), argv.data());
    config.config_file_path = file.path;
    config.serve_port = 9812;
    const auto differences = Json::diff(Json::parse(serializeOrchestrationConfig(config)),
                                        Json::parse(serializeOrchestrationConfig(parsed)));
    EXPECT_TRUE(differences.empty()) << differences.dump(2);
    EXPECT_TRUE(std::holds_alternative<ApplyOrchestrationRequest>(resolveOrchestrationIntent(parsed)));
}

TEST(OrchestrationConfigDocument, AutomaticConstraintsAndUnresolvedNumaRemainUnresolved)
{
    OrchestrationConfig config;
    config.automatic_planning.only_backends = std::vector{DeviceType::ROCm, DeviceType::CPU};
    config.automatic_planning.only_strategies = std::vector{OrchestrationStrategy::ExpertOverlay};
    config.automatic_planning.prefer_backend = DeviceType::ROCm;
    config.automatic_planning.prefer_strategy = OrchestrationStrategy::ExpertOverlay;
    config.automatic_planning.workload = OrchestrationPlanningWorkload(512, 384);
    config.tp_devices = {GlobalDeviceAddress::cuda(0)};
    config.device_map = {{2, GlobalDeviceAddress::cpu(1, "other-host")}};
    config.device_map_numa_explicit = {{2, true}};
    config.pp_stage_definitions = {{0, "stage-zero", 0, 11}, {1, "stage-one", 12, 39}};
    const auto text = serializeOrchestrationConfig(config);
    const auto parsed = deserializeOrchestrationConfig(text);
    EXPECT_EQ(serializeOrchestrationConfig(parsed), text);
    EXPECT_EQ(parsed.automatic_planning.workload, config.automatic_planning.workload);
    EXPECT_EQ(parsed.tp_devices[0].numa_node, NUMA_NODE_UNKNOWN);
    EXPECT_FALSE(parsed.moe_rebalance.migration_execution_streams.has_value());
    EXPECT_FALSE(parsed.moe_rebalance.migration_cycles_per_wave.has_value());
}

TEST(OrchestrationConfigDocument, WorkloadRoundTripRejectsPartialObjectsAndNumericCoercion)
{
    OrchestrationConfig config;
    config.automatic_planning.workload = OrchestrationPlanningWorkload(512, 384);
    const auto encoded = serializeOrchestrationConfig(config);
    const auto valid = Json::parse(encoded);
    EXPECT_EQ(deserializeOrchestrationConfig(encoded).automatic_planning.workload,
        config.automatic_planning.workload);
    // Default concurrency==1 omits concurrent_requests for backward compatibility; >1 round-trips losslessly.
    EXPECT_FALSE(valid["configuration"]["automatic_planning"]["workload"].contains("concurrent_requests"));
    {
        OrchestrationConfig batched = config;
        batched.automatic_planning.workload = OrchestrationPlanningWorkload(512, 384, 4);
        const auto batched_encoded = serializeOrchestrationConfig(batched);
        const auto batched_json = Json::parse(batched_encoded);
        EXPECT_EQ(batched_json["configuration"]["automatic_planning"]["workload"]["concurrent_requests"], 4);
        const auto restored = deserializeOrchestrationConfig(batched_encoded);
        EXPECT_EQ(restored.automatic_planning.workload, OrchestrationPlanningWorkload(512, 384, 4));
        EXPECT_EQ(serializeOrchestrationConfig(restored), batched_encoded);
    }
    for (const Json &bad : std::vector<Json>{
        Json::object(), Json{{"prompt_tokens", 512}}, Json{{"generation_tokens", 384}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", 384}, {"typo", 1}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", 384}, {"concurrent_requests", 0}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", 384}, {"concurrent_requests", -1}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", 384}, {"concurrent_requests", "4"}},
        Json{{"prompt_tokens", 0}, {"generation_tokens", 384}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", -1}},
        Json{{"prompt_tokens", 512.0}, {"generation_tokens", 384}},
        Json{{"prompt_tokens", "512"}, {"generation_tokens", 384}},
        Json{{"prompt_tokens", 512}, {"generation_tokens", 2147483648LL}}, Json::array({512, 384})})
    {
        auto malformed = valid;
        malformed["configuration"]["automatic_planning"]["workload"] = bad;
        EXPECT_THROW((void)deserializeOrchestrationConfig(malformed.dump()), std::invalid_argument) << bad;
    }
}

TEST(OrchestrationConfigDocument, EveryRequiredOrExtraObjectFieldIsRejected)
{
    const Json document = Json::parse(serializeOrchestrationConfig(example(DeviceType::CUDA)));
    // Sweep the entire nested document, including every field in MTP, prefix,
    // domains and movement. Only the explicitly additive local-cache,
    // pipeline-width and prefix-slot hints may be absent and normalize to
    // their default; all other fields retain their strict required-field contract.
    const auto visit = [&](const auto &self, const Json &node, const Json::json_pointer &path) -> void
    {
        if (node.is_object())
        {
            auto extra = document;
            extra[path]["typo"] = true;
            EXPECT_THROW((void)deserializeOrchestrationConfig(extra.dump()), std::invalid_argument) << path;
            for (const auto &[key, value] : node.items())
            {
                auto missing = document;
                missing[path].erase(key);
                const auto field = (path / key).to_string();
                if (field == "/configuration/ngram_table_policy/gpu_adaptive/local_hot_cache" ||
                    field == "/configuration/automatic_planning/pipeline_stage_widths" ||
                    field == "/configuration/moe_startup_seeding" ||
                    field == "/configuration/mtp_draft_diet" ||
                    field == "/configuration/prefix_cache/slots" ||
                    field == "/configuration/prefix_cache/storage_authored")
                {
                    ASSERT_TRUE(value.is_null() || value == false);
                    const auto decoded = deserializeOrchestrationConfig(missing.dump());
                    EXPECT_FALSE(decoded.ngram_table_policy.gpu_adaptive.local_hot_cache);
                    EXPECT_FALSE(decoded.automatic_planning.pipeline_stage_widths);
                    EXPECT_FALSE(decoded.moe_startup_seeding);
                    EXPECT_FALSE(decoded.mtp_draft_diet);
                    EXPECT_FALSE(decoded.prefix_cache.slots);
                    EXPECT_FALSE(decoded.prefix_cache.storage_authored);
                    EXPECT_EQ(Json::parse(serializeOrchestrationConfig(decoded)), document);
                }
                else if (field == "/configuration/scatter_weights" ||
                         field == "/configuration/scatter_cache_dir")
                {
                    const auto decoded = deserializeOrchestrationConfig(missing.dump());
                    if (field == "/configuration/scatter_weights")
                        EXPECT_EQ(decoded.scatter_weights, ModelWeightScatterMode::Auto);
                    else
                        EXPECT_TRUE(decoded.scatter_cache_dir.empty());
                    EXPECT_EQ(Json::parse(serializeOrchestrationConfig(decoded)), document);
                }
                else
                    EXPECT_THROW((void)deserializeOrchestrationConfig(missing.dump()), std::invalid_argument)
                        << path << "/" << key;
                self(self, value, path / key);
            }
        }
        else if (node.is_array())
            for (size_t i = 0; i < node.size(); ++i) self(self, node[i], path / std::to_string(i));
    };
    visit(visit, document, Json::json_pointer{});
}

TEST(OrchestrationConfigDocument, BadTypesEnumsOverflowAndDuplicateKeysFailAtInputBoundary)
{
    const Json base = Json::parse(serializeOrchestrationConfig(example(DeviceType::ROCm)));
    for (const auto &[path, value] : std::vector<std::pair<std::string, Json>>{
             {"/schema_version", 1}, {"/schema_version", 2}, {"/schema_version", 3}, {"/schema_version", 4}, {"/schema_version", 5}, {"/schema_version", 6}, {"/schema_version", 7}, {"/schema_version", 8}, {"/schema_version", 9}, {"/schema_version", kOrchestrationConfigDocumentSchemaVersion+1}, {"/schema_version", static_cast<double>(kOrchestrationConfigDocumentSchemaVersion)}, {"/kind", "memory-report"},
             {"/configuration/mpi_procs", "3"}, {"/configuration/mpi_procs", 1ull << 32},
             {"/configuration/mtp/enabled", 1}, {"/configuration/mtp/draft_tokens", 1.5},
             {"/configuration/mtp/verify_mode", "invented"}, {"/configuration/mtp/verify_mode", 0},
             {"/configuration/max_cpu_memory_mb", -1}, {"/configuration/prefix_cache/ram_budget_bytes", -1},
             {"/configuration/temperature", 1e300}, {"/configuration/hostfile", nullptr},
             {"/configuration/moe_rebalance/migration_transfer_slots", 1ull << 32},
             {"/configuration/moe_routed_expert_plan/replica_cache_capacity/admitted", 99},
             {"/configuration/topology_tree", Json::object()}, {"/configuration/topology_string", "TP(x)"}})
    {
        auto changed = base;
        changed[Json::json_pointer(path)] = value;
        EXPECT_THROW((void)deserializeOrchestrationConfig(changed.dump()), std::invalid_argument) << path << "=" << value;
    }
    const auto duplicated = [](std::string text, const std::string &field)
    {
        const auto start = text.find('"' + field + '"');
        text.insert(start, '"' + field + "\": null, ");
        return text;
    };
    for (const auto *key : {"schema_version", "migration_execution_streams", "hostfile", "demote_zero_accept_rate"})
        EXPECT_THROW((void)deserializeOrchestrationConfig(duplicated(base.dump(), key)), std::invalid_argument);
    EXPECT_THROW(OrchestrationConfigParser{}.parseYamlString("{broken json"), std::invalid_argument);
}

TEST(OrchestrationConfigDocument, SavedExecutionRanksRetainOrderAndRejectInvalidMembership)
{
    auto config = example(DeviceType::CUDA);
    const Json document = Json::parse(serializeOrchestrationConfig(config));
    const auto loaded = OrchestrationConfigParser{}.parseYamlString(document.dump());
    ASSERT_TRUE(loaded.execution_rank_selection);
    EXPECT_EQ(loaded.execution_rank_selection->discoveryRanks(), (std::vector<int>{4, 2, 1}));
    EXPECT_EQ(loaded.execution_rank_selection->executionRank(4), 0);
    EXPECT_FALSE(loaded.execution_rank_selection->executionRank(0));
    for (const Json &bad : {Json::array(), Json::array({0, 0}), Json::array({-1}),
                           Json::array({1.0}), Json::array({true}), Json::array({1ull << 32}),
                           Json::object(), Json("1,0")})
    {
        auto malformed = document;
        malformed["configuration"]["execution_rank_selection"] = bad;
        EXPECT_THROW((void)deserializeOrchestrationConfig(malformed.dump()), std::invalid_argument) << bad;
    }
    // A selected communicator alone does not supply a device/domain layout.
    // It must not silently turn an unfinished saved plan into an automatic run.
    OrchestrationConfig missing;
    missing.execution_rank_selection = ExecutionRankSelection({1});
    EXPECT_THROW((void)resolveOrchestrationIntent(missing), std::invalid_argument);
    missing.planning_mode = OrchestrationPlanningMode::Apply;
    EXPECT_THROW((void)resolveOrchestrationIntent(missing), std::invalid_argument);
}

TEST(OrchestrationConfigDocument, WriterRejectsInvalidStatesRatherThanSerializingDefaults)
{
    OrchestrationConfig config;
    config.mtp.verify_mode = static_cast<MTPVerifyMode>(127);
    EXPECT_THROW((void)serializeOrchestrationConfig(config), std::invalid_argument);
    config.mtp.verify_mode = MTPVerifyMode::Greedy;
    config.temperature = std::numeric_limits<float>::infinity();
    EXPECT_THROW((void)serializeOrchestrationConfig(config), std::invalid_argument);
    config.temperature = 0.8f;
    config.mtp.depth_policy.demote_zero_accept_rate = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)serializeOrchestrationConfig(config), std::invalid_argument);
    config.mtp.depth_policy.demote_zero_accept_rate.reset();
    config.topology_tree.emplace();
    EXPECT_THROW((void)serializeOrchestrationConfig(config), std::invalid_argument);
}

TEST(OrchestrationConfigDocument, DocumentCannotBypassProductionActivationAdmission)
{
    auto document = Json::parse(serializeOrchestrationConfig(OrchestrationConfig{}));
    for (const auto *precision : {"fp16", "bf16", "q8_1", "nonsense"})
    {
        document["configuration"]["activation_precision"] = precision;
        EXPECT_THROW(OrchestrationConfigParser{}.parseYamlString(document.dump()), std::invalid_argument);
    }
}

TEST(OrchestrationConfigDocument, SavedPrefillAndDeterministicPoliciesReachTheSameStartupAuthority)
{
    StartupEnvironment restore;
    OrchestrationConfigParser parser;
    std::vector<std::string> args{"llaminar2", "--prefill-max-bucket-size", "1024", "--deterministic"};
    std::vector<char *> argv;
    for (auto &argument : args) argv.push_back(argument.data());
    const auto configured = parser.parseArgs(argv.size(), argv.data());
    ASSERT_EQ(configured.prefill_max_bucket_size, 1024);
    const ConfigFile file(serializeOrchestrationConfig(configured));

    ASSERT_EQ(setenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES", "64,256", 1), 0);
    ASSERT_EQ(setenv("LLAMINAR_DETERMINISTIC", "0", 1), 0);
    mutableDebugEnv().reload();
    ASSERT_FALSE(debugEnv().gemm.deterministic);
    const auto loaded = parser.parseYamlFile(file.path);
    EXPECT_EQ(serializeOrchestrationConfig(loaded), serializeOrchestrationConfig(configured));
    EXPECT_TRUE(debugEnv().gemm.deterministic);
    EXPECT_EQ(debugEnv().execution.prefill_graph_bucket_sizes, prefillGraphBucketSizes(1024));

    args = {"llaminar2", "--prefill-max-bucket-size", "256", "--config=" + file.path};
    argv.clear();
    for (auto &argument : args) argv.push_back(argument.data());
    const auto overridden = parser.parseArgs(argv.size(), argv.data());
    EXPECT_EQ(overridden.prefill_max_bucket_size, 256);
    EXPECT_EQ(debugEnv().execution.prefill_graph_bucket_sizes, prefillGraphBucketSizes(256));

    const auto yaml = parser.parseYamlString("prefill_max_bucket_size: 768\ndeterministic: true\n");
    EXPECT_EQ(yaml.prefill_max_bucket_size, 768);
    EXPECT_EQ(yaml.temperature, 0.0f);
    EXPECT_EQ(debugEnv().execution.prefill_graph_bucket_sizes, prefillGraphBucketSizes(768));
}

TEST(OrchestrationConfigDocument, InvalidPrefillDocumentCannotPublishKernelPolicy)
{
    StartupEnvironment restore;
    ASSERT_EQ(setenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES", "64,256", 1), 0);
    ASSERT_EQ(setenv("LLAMINAR_DETERMINISTIC", "0", 1), 0);
    mutableDebugEnv().reload();
    OrchestrationConfig config;
    config.deterministic = true;
    for (const int cap : {0, -1})
    {
        config.prefill_max_bucket_size = cap;
        EXPECT_THROW(OrchestrationConfigParser{}.parseYamlString(serializeOrchestrationConfig(config)), std::invalid_argument);
        EXPECT_FALSE(debugEnv().gemm.deterministic);
        EXPECT_STREQ(std::getenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES"), "64,256");
    }
}

/** @test Native storage intent and exact large window counts round-trip without defaults. */
TEST(OrchestrationConfigDocument, NgramStorageIsLosslessAndRequired)
{
    for (const auto mode : {ImmutableRowStoragePreference::Automatic, ImmutableRowStoragePreference::VRAM,
                            ImmutableRowStoragePreference::RAM, ImmutableRowStoragePreference::MemoryMapped})
    {
        auto config = example(DeviceType::CPU);
        config.ngram_table_policy = {mode};
        const auto document = serializeOrchestrationConfig(config);
        const auto decoded = deserializeOrchestrationConfig(document);
        EXPECT_EQ(decoded.ngram_table_policy, config.ngram_table_policy);
        auto missing = Json::parse(document);
        missing["configuration"].erase("ngram_table_policy");
        EXPECT_THROW((void)deserializeOrchestrationConfig(missing.dump()), std::invalid_argument);
        auto invalid = Json::parse(document);
        invalid["configuration"]["ngram_table_policy"]["window_count"] = 4; // A field of older documents.
        EXPECT_THROW((void)deserializeOrchestrationConfig(invalid.dump()), std::invalid_argument);
        config.ngram_table_policy.storage = static_cast<ImmutableRowStoragePreference>(255);
        EXPECT_THROW((void)serializeOrchestrationConfig(config), std::invalid_argument);
    }
}

/** @test Documents preserve requested adaptive ceilings even when the final solve admits zero slots. */
TEST(OrchestrationConfigDocument, NgramHostAdaptiveRamSsdExactDocumentAndMixedArmRejection)
{
    for(const std::uint64_t rows:{0u,37u})
    {
        auto c=example(DeviceType::CPU);c.ngram_table_policy={ImmutableRowStoragePreference::HostAdaptiveRAMSSD};
        c.ngram_table_policy.host_adaptive={rows,0,{.aging_accesses=97,.protected_numerator=2,.protected_denominator=5}};
        const auto document=serializeOrchestrationConfig(c);const auto decoded=deserializeOrchestrationConfig(document);
        EXPECT_EQ(decoded.ngram_table_policy,c.ngram_table_policy);
        auto bad=Json::parse(document);bad["configuration"]["ngram_table_policy"].erase("host_adaptive");
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(document);bad["configuration"]["ngram_table_policy"]["host_adaptive"]["policy"]["aging_accesses"]=0;
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(document);bad["configuration"]["ngram_table_policy"]["storage"]="RAM";
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
    }
}

/** @test Explicit distribution is lossless, mandatory in schema9 and never inferred from VRAM. */
TEST(Test__OrchestrationConfigDocument, FixedHeadDistributionRoundTripAndStrictArm)
{
    auto c=example(DeviceType::CUDA);c.ngram_table_policy={ImmutableRowStoragePreference::VRAM};
    EXPECT_EQ(c.ngram_table_policy.distribution,ImmutableRowTableDistribution::Replicated);
    c.ngram_table_policy.distribution=ImmutableRowTableDistribution::FixedHeadSharded;
    const auto document=serializeOrchestrationConfig(c);
    EXPECT_EQ(deserializeOrchestrationConfig(document).ngram_table_policy,c.ngram_table_policy);
    auto bad=Json::parse(document);bad["configuration"]["ngram_table_policy"].erase("distribution");
    EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
    bad=Json::parse(document);bad["configuration"]["ngram_table_policy"]["distribution"]="unknown";
    EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
    bad=Json::parse(document);bad["schema_version"]=8;
    EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
    auto cpu_sharded = example(DeviceType::CPU);
    cpu_sharded.ngram_table_policy = {ImmutableRowStoragePreference::RAM};
    cpu_sharded.ngram_table_policy.distribution = ImmutableRowTableDistribution::FixedHeadSharded;
    const auto cpu_doc = serializeOrchestrationConfig(cpu_sharded);
    EXPECT_EQ(deserializeOrchestrationConfig(cpu_doc).ngram_table_policy, cpu_sharded.ngram_table_policy);
    for(const auto mode:{ImmutableRowStoragePreference::Automatic,
        ImmutableRowStoragePreference::MemoryMapped,ImmutableRowStoragePreference::HostAdaptiveRAMSSD})
    {
        c.ngram_table_policy.storage=mode;
        EXPECT_THROW((void)serializeOrchestrationConfig(c),std::invalid_argument);
    }
}

/** @test The explicit mixed request survives lossless documents with every independent original ceiling/policy. */
TEST(OrchestrationConfigDocument, GPUAdaptiveRequestIsLosslessWithoutEnteringAutomaticOrWholeTierModes)
{
    for(const std::uint64_t rows:{0u,64u})
    {
        auto c=example(DeviceType::CUDA);auto &p=c.ngram_table_policy;
        p.storage=ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD;
        p.gpu_adaptive={rows,1u<<20,{.aging_accesses=97,.protected_numerator=2,.protected_denominator=5},
            {rows,2u<<20,{.aging_accesses=113,.protected_numerator=1,.protected_denominator=3}}};
        const auto text=serializeOrchestrationConfig(c);
        EXPECT_EQ(deserializeOrchestrationConfig(text).ngram_table_policy,p);
        auto bad=Json::parse(text);bad["configuration"]["ngram_table_policy"].erase("gpu_adaptive");
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(text);bad["configuration"]["ngram_table_policy"]["storage"]="MemoryMapped";
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(text);bad["configuration"]["ngram_table_policy"]["gpu_adaptive"]["gpu_policy"]["aging_accesses"]=0;
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(text);bad["configuration"]["ngram_table_policy"]["gpu_adaptive"]["host"]["policy"]["protected_denominator"]=0;
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
        bad=Json::parse(text);bad["configuration"]["ngram_table_policy"]["distribution"]="FixedHeadSharded";
        EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()),std::invalid_argument);
    }
}

namespace
{
    /** @return Complete synthetic internal metadata, never an authored startup policy. */
    MTPDepthPolicyScope documentScope()
    {
        return {MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,
                4, 1, 15, 512, 7, 16, 2, 1, 0};
    }
}

TEST(OrchestrationConfigDocument, FrozenMTPDepthScopeRoundTripsLosslesslyAtCurrentSchema)
{
    static_assert(kOrchestrationConfigDocumentSchemaVersion == 16);
    for (const auto width : {MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket,
                             MTPVerifierPhysicalWidthPolicy::DynamicDeviceEnvelope,
                             MTPVerifierPhysicalWidthPolicy::ExactLogicalRows})
    {
        OrchestrationConfig internal;
        internal.mtp.depth_policy.backend = MTPDepthPolicyBackend::ROCm;
        internal.mtp.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        internal.mtp.depth_policy.scope = documentScope();
        internal.mtp.depth_policy.scope.verifier_width_policy = width;
        const auto document = serializeOrchestrationConfig(internal);
        const auto decoded = deserializeOrchestrationConfig(document);
        EXPECT_EQ(decoded.mtp.depth_policy.scope, internal.mtp.depth_policy.scope);
        EXPECT_EQ(serializeOrchestrationConfig(decoded), document);
        const auto json = Json::parse(document);
        EXPECT_EQ(json.at("schema_version"), 16);
        const auto &scope = json.at("configuration").at("mtp").at("depth_policy").at("scope");
        EXPECT_EQ(scope.size(), 10);
        EXPECT_TRUE(scope.at("verifier_width_policy").is_string());
    }
    const auto generic = serializeOrchestrationConfig(OrchestrationConfig{});
    EXPECT_EQ(deserializeOrchestrationConfig(generic).mtp.depth_policy.scope, MTPDepthPolicyScope{});
}

TEST(OrchestrationConfigDocument, FrozenMTPDepthScopeRejectsMalformedFieldsAndOldSchema)
{
    OrchestrationConfig internal;
    internal.mtp.depth_policy.scope = documentScope();
    const auto valid = Json::parse(serializeOrchestrationConfig(internal));
    const Json::json_pointer location("/configuration/mtp/depth_policy/scope");
    for (const auto *field : {"verifier_width_policy", "tp_width", "pp_stages", "retained_depth",
                             "hidden_dim", "main_layers", "expert_count", "experts_per_token",
                             "compute_capability_major", "compute_capability_minor"})
    {
        auto missing = valid;
        missing[location].erase(field);
        EXPECT_THROW((void)deserializeOrchestrationConfig(missing.dump()), std::invalid_argument) << field;
    }
    auto extra = valid;
    extra[location]["invented_scope"] = 1;
    EXPECT_THROW((void)deserializeOrchestrationConfig(extra.dump()), std::invalid_argument);
    for (const auto &[field, replacement] : std::vector<std::pair<std::string, Json>>{
            {"verifier_width_policy", "exact_logical_rows"}, {"verifier_width_policy", 2},
            {"tp_width", 4.0}, {"tp_width", "4"}, {"tp_width", false},
            {"tp_width", std::numeric_limits<std::uint64_t>::max()},
            {"tp_width", 0}, {"hidden_dim", 0}, {"retained_depth", 16},
            {"experts_per_token", 17}, {"compute_capability_major", 0},
            {"compute_capability_minor", -1}})
    {
        auto malformed = valid;
        malformed[location][field] = replacement;
        EXPECT_THROW((void)deserializeOrchestrationConfig(malformed.dump()), std::invalid_argument) << field;
    }
    for (const Json version : {Json(kOrchestrationConfigDocumentSchemaVersion - 1),
                               Json(kOrchestrationConfigDocumentSchemaVersion + 1),
                               Json(static_cast<double>(kOrchestrationConfigDocumentSchemaVersion))})
    {
        auto old = valid;
        old["schema_version"] = version;
        EXPECT_THROW((void)deserializeOrchestrationConfig(old.dump()), std::invalid_argument);
    }
    internal.mtp.depth_policy.scope.tp_width = 0;
    EXPECT_NE(internal.mtp.depth_policy.scope, MTPDepthPolicyScope{});
    EXPECT_FALSE(internal.mtp.depth_policy.scope.valid());
    EXPECT_THROW((void)serializeOrchestrationConfig(internal), std::invalid_argument);
}

TEST(OrchestrationConfigDocument, FrozenMTPDepthScopeCannotAuthorStartupOrRequest)
{
    StartupEnvironment restore;
    ASSERT_EQ(setenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES", "64,256", 1), 0);
    ASSERT_EQ(setenv("LLAMINAR_DETERMINISTIC", "0", 1), 0);
    mutableDebugEnv().reload();
    OrchestrationConfig authored;
    authored.prefill_max_bucket_size = 1024;
    authored.deterministic = true;
    authored.mtp.depth_policy.scope = documentScope();
    const auto document = serializeOrchestrationConfig(authored); // Metadata codec is intentionally lossless.
    EXPECT_EQ(deserializeOrchestrationConfig(document).mtp.depth_policy.scope, documentScope());
    EXPECT_THROW((void)OrchestrationConfigParser{}.parseYamlString(document), std::invalid_argument);
    EXPECT_STREQ(std::getenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES"), "64,256");
    EXPECT_STREQ(std::getenv("LLAMINAR_DETERMINISTIC"), "0");
    for (const bool partial : {false, true})
    {
        auto candidate = authored;
        if (partial) candidate.mtp.depth_policy.scope.tp_width = 0;
        const auto errors = ConfigValidator::createStandard().validate(candidate);
        EXPECT_TRUE(std::any_of(errors.begin(), errors.end(), [](const auto &error) {
            return error.rule_id == "mtp-learned-scope-authority";
        }));
        EXPECT_THROW(publishOrchestrationStartupPolicy(candidate), std::invalid_argument);
        EXPECT_STREQ(std::getenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES"), "64,256");
        EXPECT_STREQ(std::getenv("LLAMINAR_DETERMINISTIC"), "0");
        // Public direct runner APIs reject before MPI, plan or model work.
        OrchestrationRunner inference(candidate, RankExecutionPlan{});
        EXPECT_FALSE(inference.initialize());
        EXPECT_NE(inference.lastError().find("runtime-derived"), std::string::npos);
        OrchestrationRunner admission(candidate, RankExecutionPlan{});
        EXPECT_FALSE(admission.initializeForDryRun());
        EXPECT_NE(admission.lastError().find("runtime-derived"), std::string::npos);
        auto request = makeMTPRequestPolicy(candidate.mtp);
        EXPECT_EQ(request.depth_policy.scope, MTPDepthPolicyScope{});
        request.depth_policy.scope = candidate.mtp.depth_policy.scope;
        EXPECT_TRUE(validateMTPRequestPolicy(request, candidate.mtp).has_value());
    }
}

/** @test A new explicit backing field never obtains a default from an older or incomplete lossless document. */
TEST(OrchestrationConfigDocument, AdaptiveFullRAMBackingRejectsOldSchemaAndMissingField){
    OrchestrationConfig config;config.ngram_table_policy.storage=ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD;
    config.ngram_table_policy.gpu_adaptive.source_backing=AdaptiveImmutableRowBacking::RAM;
    const auto valid=nlohmann::json::parse(serializeOrchestrationConfig(config));EXPECT_EQ(valid.at("schema_version"),16);
    EXPECT_EQ(deserializeOrchestrationConfig(valid.dump()).ngram_table_policy,config.ngram_table_policy);
    auto old=valid;old["schema_version"]=11;EXPECT_THROW(deserializeOrchestrationConfig(old.dump()),std::invalid_argument);
    // Schema 14 adds the typed serving-capacity intent axes (design §9.4). The
    // fail-closed older-document policy rejects v13 whole-document rather than
    // silently defaulting the new axes.
    auto v13=valid;v13["schema_version"]=13;EXPECT_THROW(deserializeOrchestrationConfig(v13.dump()),std::invalid_argument);
    auto missing=valid;missing["configuration"]["ngram_table_policy"]["gpu_adaptive"].erase("source_backing");
    EXPECT_THROW(deserializeOrchestrationConfig(missing.dump()),std::invalid_argument);
    auto foreign=valid;foreign["configuration"]["ngram_table_policy"]["gpu_adaptive"]["source_backing"]="Foreign";
    EXPECT_THROW(deserializeOrchestrationConfig(foreign.dump()),std::invalid_argument);
}

/** @test Optional absent/null differs from explicit C0 and overrides preserve exact readers. */
TEST(OrchestrationConfigDocument, NgramLocalHotCacheAbsentNullC0AndOverrides)
{
    OrchestrationConfig c;
    c.ngram_table_policy.storage = ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD;
    c.ngram_table_policy.gpu_adaptive.placement = parseAdaptiveGPUCachePlacement("0:rocm:0/128/1048576@0:cuda:0");
    auto shared = nlohmann::json::parse(serializeOrchestrationConfig(c));
    EXPECT_TRUE(shared["configuration"]["ngram_table_policy"]["gpu_adaptive"]["local_hot_cache"].is_null());
    auto old_shared = shared;
    old_shared["configuration"]["ngram_table_policy"]["gpu_adaptive"].erase("local_hot_cache");
    EXPECT_EQ(deserializeOrchestrationConfig(old_shared.dump()).ngram_table_policy, c.ngram_table_policy);
    c.ngram_table_policy.gpu_adaptive.local_hot_cache.emplace();
    c.ngram_table_policy.gpu_adaptive.local_hot_cache->consumer_overrides = {
        {{0, DeviceType::CUDA, 1}, 17, 4096}};
    const auto decoded = deserializeOrchestrationConfig(serializeOrchestrationConfig(c));
    EXPECT_EQ(decoded.ngram_table_policy, c.ngram_table_policy);
    ASSERT_TRUE(decoded.ngram_table_policy.gpu_adaptive.local_hot_cache);
    EXPECT_EQ(decoded.ngram_table_policy.gpu_adaptive.local_hot_cache->maximum_cache_rows, 0u);
    const std::array readers{AdaptiveGPUCacheParticipant{0,DeviceType::CUDA,0}, AdaptiveGPUCacheParticipant{0,DeviceType::CUDA,1}};
    auto local = *decoded.ngram_table_policy.gpu_adaptive.local_hot_cache;
    EXPECT_NO_THROW(local.requireConsumers(readers));
    EXPECT_EQ(local.ceilingsFor(readers[1]).maximum_cache_rows, 17u);
    EXPECT_EQ(local.ceilingsFor(readers[0]).maximum_cache_rows, 0u);
    local.consumer_overrides.push_back(local.consumer_overrides.front());
    EXPECT_THROW(local.validate(), std::invalid_argument);
    local.consumer_overrides = {{{0,DeviceType::CUDA,2},17,4096}};
    EXPECT_THROW(local.requireConsumers(readers), std::invalid_argument);
    local.policy.protected_denominator = 0;
    EXPECT_THROW(local.validate(), std::invalid_argument);
}

/** @test Resolved hardware bindings stay lossless values without becoming trusted runtime authority. */
TEST(OrchestrationConfigDocument, ObservedRouteBindingRoundTripsLosslesslyAtCurrentSchema) {
    auto config=example(DeviceType::ROCm);
    const auto unbound=serializeOrchestrationConfig(config);
    EXPECT_FALSE(deserializeOrchestrationConfig(unbound).moe_routed_expert_plan->observed_route_transport);
    EXPECT_FALSE(deserializeOrchestrationConfig(unbound).moe_routed_expert_plan->observed_route_diagnostic);
    auto& plan=*config.moe_routed_expert_plan;
    plan.observed_route_transport=MoEOverlayNodeLocalRouteTransportPolicy{
        .ordinary_prefill=MoEOverlayNodeLocalRouteTransport::MappedSparse,
        .decode=MoEOverlayNodeLocalRouteTransport::NativeCollective};
    plan.observed_route_diagnostic=MoEOverlayNodeLocalRouteTransport::MappedSparse;
    const auto text=serializeOrchestrationConfig(config);const auto restored=deserializeOrchestrationConfig(text);
    ASSERT_TRUE(restored.moe_routed_expert_plan);
    EXPECT_EQ(restored.moe_routed_expert_plan->observed_route_transport,plan.observed_route_transport);
    EXPECT_EQ(restored.moe_routed_expert_plan->observed_route_diagnostic,plan.observed_route_diagnostic);
    EXPECT_EQ(serializeOrchestrationConfig(restored),text);EXPECT_NE(text,unbound);
    const auto json=Json::parse(text);EXPECT_EQ(json.at("schema_version"), kOrchestrationConfigDocumentSchemaVersion);
    EXPECT_EQ(json.at("configuration").at("moe_routed_expert_plan").at("observed_route_transport").at("decode"),"NativeCollective");
}
/** @test New required binding fields have strict types/enums and cannot enter through an old schema. */
TEST(OrchestrationConfigDocument, ObservedRouteBindingRejectsMissingMalformedAndOldSchema) {
    auto config=example(DeviceType::CUDA);
    config.moe_routed_expert_plan->observed_route_transport=MoEOverlayNodeLocalRouteTransportPolicy{
        .ordinary_prefill=MoEOverlayNodeLocalRouteTransport::MappedSparse,
        .decode=MoEOverlayNodeLocalRouteTransport::NativeCollective};
    config.moe_routed_expert_plan->observed_route_diagnostic=MoEOverlayNodeLocalRouteTransport::MappedSparse;
    const auto valid=Json::parse(serializeOrchestrationConfig(config));
    const Json::json_pointer plan("/configuration/moe_routed_expert_plan");
    for(const auto* field:{"observed_route_transport","observed_route_diagnostic"}) {
        auto missing=valid;missing[plan].erase(field);
        EXPECT_THROW((void)deserializeOrchestrationConfig(missing.dump()),std::invalid_argument)<<field;
    }
    for(const auto& [field,value]:std::vector<std::pair<std::string,Json>>{
        {"observed_route_transport",true},{"observed_route_transport",Json{{"ordinary_prefill","MappedSparse"}}},
        {"observed_route_transport",Json{{"ordinary_prefill","MappedSparse"},{"decode","Foreign"}}},
        {"observed_route_diagnostic",3},{"observed_route_diagnostic","mapped_sparse"}}) {
        auto malformed=valid;malformed[plan][field]=value;
        EXPECT_THROW((void)deserializeOrchestrationConfig(malformed.dump()),std::invalid_argument)<<field;
    }
    auto old=valid;old["schema_version"]=12;
    EXPECT_THROW((void)deserializeOrchestrationConfig(old.dump()),std::invalid_argument);
}


/** @test Documents cannot carry executable policy derived from the local GPU inventory. */
TEST(OrchestrationConfigDocument, ObservedRouteBindingDoesNotPublishDerivedGPUKernelPolicy) {
    auto config = example(DeviceType::ROCm);
    const auto authored = serializeOrchestrationConfig(config);
    auto &plan = *config.moe_routed_expert_plan;
    plan.local_gpu_expert_kernel_policy = LocalGPUExpertKernelPolicy::QFNMI50TP4;
    plan.gpu_expert_intermediate_tiling = GPUExpertIntermediateTiling::BalancedNativeK32;

    EXPECT_EQ(serializeOrchestrationConfig(config), authored);
    const auto restored = deserializeOrchestrationConfig(authored);
    ASSERT_TRUE(restored.moe_routed_expert_plan);
    EXPECT_EQ(restored.moe_routed_expert_plan->local_gpu_expert_kernel_policy,
              LocalGPUExpertKernelPolicy::Generic);
    EXPECT_EQ(restored.moe_routed_expert_plan->gpu_expert_intermediate_tiling,
              GPUExpertIntermediateTiling::Coarse128);
    EXPECT_EQ(serializeOrchestrationConfig(restored), authored);

    const Json::json_pointer plan_path("/configuration/moe_routed_expert_plan");
    const auto document = Json::parse(authored);
    for (const auto &[field, value] : std::array{
             std::pair{"local_gpu_expert_kernel_policy", "QFNMI50TP4"},
             std::pair{"gpu_expert_intermediate_tiling", "BalancedNativeK32"}}) {
        auto injected = document;
        injected[plan_path][field] = value;
        EXPECT_THROW((void)deserializeOrchestrationConfig(injected.dump()), std::invalid_argument) << field;
    }
}

/** @test Additive Track 72B startup seeding round-trips losslessly and stays backward-compatible with v13 plans. */
TEST(OrchestrationConfigDocument, StartupSeedingRoundTripsLosslesslyAndRejectsMalformed) {
    auto config = example(DeviceType::CUDA);
    const auto unseeded = serializeOrchestrationConfig(config);
    auto legacy = Json::parse(unseeded);
    ASSERT_TRUE(legacy.at("configuration").at("moe_startup_seeding").is_null());
    legacy["configuration"].erase("moe_startup_seeding");
    const auto decoded_legacy = deserializeOrchestrationConfig(legacy.dump());
    EXPECT_FALSE(decoded_legacy.moe_startup_seeding);
    EXPECT_EQ(serializeOrchestrationConfig(decoded_legacy), unseeded);

    config.moe_startup_seeding = MoERoutedExpertStartupSeedingConfig{
        .mode = MoERoutedExpertStartupSeedingMode::PooledWeightedMixture,
        .prior_path = "/tmp/model.moe-routing-prior.json",
        .export_prior_path = "/tmp/export.moe-routing-prior.json",
        .export_domain_name = "cpp20",
        .export_domain_weight = 1.5,
    };
    const auto seeded_text = serializeOrchestrationConfig(config);
    const auto restored = deserializeOrchestrationConfig(seeded_text);
    ASSERT_TRUE(restored.moe_startup_seeding);
    EXPECT_EQ(*restored.moe_startup_seeding, *config.moe_startup_seeding);
    EXPECT_EQ(serializeOrchestrationConfig(restored), seeded_text);

    auto bad = Json::parse(seeded_text);
    bad["configuration"]["moe_startup_seeding"]["mode"] = "UnknownPolicy";
    EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()), std::invalid_argument);
    bad = Json::parse(seeded_text);
    bad["configuration"]["moe_startup_seeding"]["typo"] = true;
    EXPECT_THROW((void)deserializeOrchestrationConfig(bad.dump()), std::invalid_argument);
}
