/**
 * @file Test__PrefixMTPConfig.cpp
 * @brief Device-free coverage of prefix/MTP configuration and request admission.
 *
 * Parser round trips retain user intent independently of topology-selected
 * defaults. Runtime/device-policy checks prove capacity and threshold values
 * are sealed consistently without touching models or accelerator state.
 */
#include <gtest/gtest.h>

#include <cstdlib>
#include <cstdint>
#include <utility>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationStartupPolicy.h"
#include "planning/PlanningModelMetadata.h"
#include "../../utils/PlanningGGUFFixture.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/mtp/MTPGraphOwnerPlan.h"
#include "execution/mtp/MTPDeviceGenerationPolicy.h"
#include "execution/mtp/MTPDepthController.h"
#include "execution/mtp/MTPRequestSamplingPolicy.h"
#include "execution/mtp/MTPModelClassPolicy.h"
#include "../../mocks/MockModelContext.h"
#include "../models/qwen4exp/Qwen4ExpMetadataFixture.h"
#include "models/qwen4exp/Qwen4ExpGraphConfigBuilder.h"
#include "execution/mpi_orchestration/RankExecutionPlan.h"
#include "models/GraphTypes.h"
#include "utils/DebugEnv.h"
#include <filesystem>
#include <nlohmann/json.hpp>

using namespace llaminar2;

namespace
{
    class ArgvHelper
    {
    public:
        ArgvHelper(std::initializer_list<const char *> args)
        {
            for (const char *arg : args)
                strings_.push_back(arg);
            for (auto &arg : strings_)
                argv_.push_back(const_cast<char *>(arg.c_str()));
        }

        int argc() const { return static_cast<int>(argv_.size()); }
        char **argv() { return argv_.data(); }

    private:
        std::vector<std::string> strings_;
        std::vector<char *> argv_;
    };

    class ScopedEnvVar
    {
    public:
        explicit ScopedEnvVar(const char *name)
            : name_(name)
        {
            if (const char *current = std::getenv(name_.c_str()))
                previous_ = current;
        }

        ~ScopedEnvVar()
        {
            if (previous_)
                ::setenv(name_.c_str(), previous_->c_str(), 1);
            else
                ::unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

        void set(const char *value)
        {
            ::setenv(name_.c_str(), value, 1);
            mutableDebugEnv().reload();
        }

        void unset()
        {
            ::unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

    private:
        std::string name_;
        std::optional<std::string> previous_;
    };
} // namespace

TEST(Test__PrefixMTPConfig, PrefixRestoreDefaultsToBoundedTieredStorage)
{
    OrchestrationConfig config;

    EXPECT_TRUE(config.prefix_cache.enabled);
    EXPECT_EQ(config.prefix_cache.storage_mode, PrefixCacheStorageMode::Tiered);
    EXPECT_EQ(config.prefix_cache.block_size, 64);
    EXPECT_EQ(
        config.prefix_cache.ram_budget_bytes,
        kDefaultPrefixCacheRamBudgetBytes);
    EXPECT_EQ(
        config.prefix_cache.device_budget_bytes,
        kDefaultPrefixCacheDeviceBudgetBytes);
    EXPECT_EQ(
        config.prefix_cache.disk_budget_bytes,
        kDefaultPrefixCacheDiskBudgetBytes);
    const char *home = std::getenv("HOME");
    ASSERT_NE(home, nullptr);
    EXPECT_EQ(
        config.prefix_cache.disk_dir,
        (std::filesystem::path(home) / ".llaminar" / "kvcache").string());
    EXPECT_EQ(config.prefix_cache.terminal_state, PrefixCacheTerminalStateMode::On);
    EXPECT_EQ(config.prefix_cache.moe_policy, PrefixCacheMoEPolicy::PlacementFingerprint);

    EXPECT_EQ(config.mtp_activation_policy, MTPActivationPolicy::Automatic);
    EXPECT_FALSE(config.mtp.enabled) << "Activation is sealed against the GGUF before admission";
    EXPECT_EQ(config.mtp.draft_tokens, 1);
    EXPECT_EQ(config.mtp.graph_capacity_draft_tokens, 0);
    EXPECT_EQ(config.mtp.max_request_batch, 1);
    EXPECT_EQ(config.mtp.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_EQ(
        config.mtp.sidecar_dense_policy,
        MTPSidecarDensePolicy::Automatic)
        << "Public authoring leaves sidecar dense/KV placement to topology compilation.";
    EXPECT_EQ(
        config.mtp.terminal_head_policy,
        MTPTerminalHeadPolicy::Automatic)
        << "Public authoring leaves terminal weights to topology compilation; "
           "CPU and GPU continuation domains have different defaults.";
    EXPECT_TRUE(config.mtp.require_terminal_hidden_for_full_hit);
    EXPECT_EQ(config.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
    EXPECT_EQ(config.mtp.depth_policy.min_depth, 1);
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 0);
    EXPECT_EQ(config.mtp.depth_policy.initial_depth, 0);
    EXPECT_TRUE(config.mtp.depth_policy.use_generated_policy)
        << "Public Dynamic defaults must select the installed scope-owned controller without a debug override";
    EXPECT_EQ(config.mtp.depth_policy.window_size, 16);
    EXPECT_EQ(config.mtp.depth_policy.min_samples, 4);
    EXPECT_EQ(config.mtp.depth_policy.cooldown_steps, 8);
    EXPECT_EQ(config.mtp.depth_policy.promote_consecutive_windows, 3);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.promote_full_accept_rate, 1.0);
    EXPECT_FALSE(config.mtp.depth_policy.demote_zero_accept_rate.has_value());
    EXPECT_DOUBLE_EQ(resolveMTPZeroAcceptDemotionRate(config.mtp), 0.30);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.demote_acceptance_rate, 0.55);
}

/** @test GGUF heads select dynamic MTP automatically; explicit off survives saved input. */
TEST(Test__PrefixMTPConfig, GGUFHeadsOwnAutomaticActivationAndExplicitDisablement)
{
    for (const bool moe : {false, true})
        for (const bool has_heads : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "moe=" << moe << " heads=" << has_heads);
            test::PlanningGGUFFixture file(moe, has_heads);
            const auto metadata = readPlanningModelMetadata(file.path());
            OrchestrationConfig automatic;
            automatic = deserializeOrchestrationConfig(serializeOrchestrationConfig(automatic));
            EXPECT_EQ(automatic.mtp_activation_policy, MTPActivationPolicy::Automatic);
            resolveMTPStartupPolicy(automatic, metadata.memoryProfile());
            EXPECT_EQ(automatic.mtp.enabled, has_heads);
            EXPECT_EQ(automatic.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
            EXPECT_EQ(automatic.mtp_activation_policy, has_heads
                ? MTPActivationPolicy::Enabled : MTPActivationPolicy::Disabled);

            ArgvHelper args({"llaminar2", "--no-mtp"});
            auto disabled = createOrchestrationConfigParser()->parseArgs(args.argc(), args.argv());
            auto roundtrip = deserializeOrchestrationConfig(serializeOrchestrationConfig(disabled));
            resolveMTPStartupPolicy(roundtrip, metadata.memoryProfile());
            EXPECT_FALSE(roundtrip.mtp.enabled);
            EXPECT_FALSE(retainsMTPGraphCapacity(roundtrip.mtp));
            EXPECT_EQ(roundtrip.mtp_activation_policy, MTPActivationPolicy::Disabled);

            OrchestrationConfigParser parser;
            for (const auto intent : {std::string("auto"), std::string("true"), std::string("false")})
            {
                auto authored = parser.parseYamlString("mtp:\n  enabled: " + intent + "\n");
                EXPECT_NE(authored.toString().find("enabled: " + intent), std::string::npos);
                if (intent == "true" && !has_heads)
                    EXPECT_THROW(resolveMTPStartupPolicy(authored, metadata.memoryProfile()), std::invalid_argument);
                else
                {
                    resolveMTPStartupPolicy(authored, metadata.memoryProfile());
                    EXPECT_EQ(authored.mtp.enabled, intent != "false" && has_heads);
                }
            }

            ArgvHelper on({"llaminar2", "--mtp"});
            auto required = createOrchestrationConfigParser()->parseArgs(on.argc(), on.argv());
            if (has_heads)
                EXPECT_NO_THROW(resolveMTPStartupPolicy(required, metadata.memoryProfile()));
            else
                EXPECT_THROW(resolveMTPStartupPolicy(required, metadata.memoryProfile()), std::invalid_argument);
        }
}

/** @test Incomplete heads fail automatic/required admission; an explicit serial graph needs none. */
TEST(Test__PrefixMTPConfig, IncompleteGGUFHeadsFailWithoutDowngradingMTP)
{
    test::PlanningGGUFFixture file(false, true);
    auto profile = readPlanningModelMetadata(file.path()).memoryProfile();
    std::erase_if(profile.tensors, [](const auto &tensor) {
        return tensor.name == "blk.2.nextn.eh_proj.weight";
    });
    for (auto activation : {MTPActivationPolicy::Automatic, MTPActivationPolicy::Enabled})
    {
        OrchestrationConfig config;
        config.mtp_activation_policy = activation;
        EXPECT_THROW(resolveMTPStartupPolicy(config, profile), std::invalid_argument);
    }
    OrchestrationConfig disabled;
    disabled.mtp_activation_policy = MTPActivationPolicy::Disabled;
    EXPECT_NO_THROW(resolveMTPStartupPolicy(disabled, profile));
    EXPECT_FALSE(disabled.mtp.enabled);
    disabled.mtp.graph_capacity_draft_tokens = 15;
    EXPECT_THROW(resolveMTPStartupPolicy(disabled, profile), std::invalid_argument);
}

/** @test Public default admits non-greedy sampling without a verification flag. */
TEST(Test__PrefixMTPConfig, DefaultMTPAdmitsStochasticSampling)
{
    ArgvHelper args({"llaminar2", "--mtp", "--mtp-depth-policy", "dynamic"});
    const auto config = createOrchestrationConfigParser()->parseArgs(args.argc(), args.argv());
    SamplingParams sampling;
    sampling.temperature = 0.7f;
    sampling.top_k = 40;
    sampling.top_p = 0.9f;
    const auto active = resolveMTPSamplingRequestConfig(
        config.mtp, makeMTPRequestPolicy(config.mtp), sampling);
    EXPECT_EQ(MTPRequestPolicy{}.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_EQ(active.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_TRUE(active.enabled);
    EXPECT_EQ(resolveMTPMaximumExecutionDraftDepth(active), 15);
    const auto dev_pol = resolveMTPDeviceGenerationDepthPolicy(active);
    const auto mtp2_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
        dev_pol.learned.backend, dev_pol.learned.model_class,
        dev_pol.learned.verify_mode, dev_pol.learned.scope);
    EXPECT_TRUE(mtp2_entry.valid);
    EXPECT_EQ(dev_pol.initial_depth, mtp2_entry.initial_depth);
}

/** @test Argmax specialization preserves intent, capacity and greedy economics. */
TEST(Test__PrefixMTPConfig, DefaultMTPGreedySpecializationPreservesPhysicalEnvelope)
{
    MTPRuntimeConfig retained;
    retained.enabled = true;
    retained.graph_capacity_draft_tokens = 15;
    retained.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    const auto requested = makeMTPRequestPolicy(retained);
    for (const auto sampling : {
             SamplingParams{.temperature = 0.0f},
             SamplingParams{.temperature = 0.8f, .top_k = 1, .top_p = 1.0f}})
    {
        const auto active = resolveMTPSamplingRequestConfig(retained, requested, sampling);
        EXPECT_EQ(active.verify_mode, MTPVerifyMode::Greedy);
        const auto dev_pol = resolveMTPDeviceGenerationDepthPolicy(active);
        const auto mtp2_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
            dev_pol.learned.backend, dev_pol.learned.model_class,
            dev_pol.learned.verify_mode, dev_pol.learned.scope);
        EXPECT_TRUE(mtp2_entry.valid);
        EXPECT_EQ(dev_pol.initial_depth, mtp2_entry.initial_depth);
        EXPECT_EQ(active.graph_capacity_draft_tokens, 15);
        EXPECT_EQ(resolveMTPRetainedDraftCapacity(active), resolveMTPRetainedDraftCapacity(retained));
        EXPECT_EQ(active.terminal_head_policy, retained.terminal_head_policy);
        EXPECT_EQ(active.sidecar_dense_policy, retained.sidecar_dense_policy);
    }
    EXPECT_EQ(retained.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_EQ(requested.verify_mode, MTPVerifyMode::SpeculativeSampling);

    // Greedy-only is an explicit restriction, not automatic stochastic intent.
    auto restricted = requested;
    restricted.verify_mode = MTPVerifyMode::Greedy;
    EXPECT_EQ(resolveMTPSamplingRequestConfig(retained, restricted, SamplingParams{}).verify_mode,
              MTPVerifyMode::Greedy);
}

/** @test Initial-depth economics cannot diverge between host and device owners. */
TEST(Test__PrefixMTPConfig, MTPInitialDepthHasOneHostAndDeviceAuthority)
{
    for (const auto backend : {MTPDepthPolicyBackend::CPU, MTPDepthPolicyBackend::CUDA, MTPDepthPolicyBackend::ROCm})
    for (const auto model : {MTPDepthPolicyModelClass::Dense, MTPDepthPolicyModelClass::MoE})
    for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
    for (const bool generated : {false, true})
    for (const int explicit_initial : {0, 1, 3, 15})
    {
        MTPRuntimeConfig active;
        active.enabled = true;
        active.verify_mode = mode;
        active.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        active.depth_policy.backend = backend;
        active.depth_policy.model_class = model;
        active.depth_policy.use_generated_policy = generated;
        active.depth_policy.initial_depth = explicit_initial;
        MTPDepthController host(resolveMTPDepthPolicyConfig(active), active.draft_tokens, mode);
        const auto device = resolveMTPDeviceGenerationDepthPolicy(active);
        ASSERT_TRUE(device.valid());
        EXPECT_EQ(device.initial_depth, host.currentDepth());
        if (explicit_initial > 0)
            EXPECT_EQ(device.initial_depth, explicit_initial);
    }

    // Dynamic MTP 2.0 CUDA lane uses the exact generated table startup depth.
    MTPRuntimeConfig learned;
    learned.enabled = true;
    learned.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    learned.depth_policy.backend = MTPDepthPolicyBackend::CUDA;
    learned.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
    const auto learned_dev = resolveMTPDeviceGenerationDepthPolicy(learned);
    const auto learned_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
        learned_dev.learned.backend, learned_dev.learned.model_class,
        learned_dev.learned.verify_mode, learned_dev.learned.scope);
    EXPECT_TRUE(learned_entry.valid);
    EXPECT_EQ(learned_dev.initial_depth, learned_entry.initial_depth);
}

/** @test Unified Dynamic MTP 2.0 decisions survive host-to-device policy admission identically. */
TEST(Test__PrefixMTPConfig, LearnedMTPWindowsAgreeAcrossExecutionOwners)
{
    using namespace sampling_math;
    int agreed_cases = 0;
    for (const auto backend : {MTPDepthPolicyBackend::CPU, MTPDepthPolicyBackend::CUDA, MTPDepthPolicyBackend::ROCm})
    for (const auto model : {MTPDepthPolicyModelClass::Dense, MTPDepthPolicyModelClass::MoE})
    for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
    for (int depth = 1; depth <= 15; ++depth)
    for (int accepted = 0; accepted <= depth; ++accepted)
    {
        MTPRuntimeConfig config;
        config.enabled = true;
        config.verify_mode = mode;
        auto &policy = config.depth_policy;
        policy.mode = MTPDepthPolicyMode::Dynamic;
        policy.backend = backend;
        policy.model_class = model;
        policy.initial_depth = depth;
        policy.window_size = policy.min_samples = 16;
        policy.cooldown_steps = 0;
        MTPDepthController host(resolveMTPDepthPolicyConfig(config), config.draft_tokens, mode);
        auto device_policy = resolveMTPDeviceGenerationDepthPolicy(config);
        device_policy.enable_per_hop_stopping = false;
        std::array<int, kDeviceGenerationControlCount> device{};
        ASSERT_TRUE(initialize_device_generation_control(1024, 1024, device_policy, device.data()));
        for (int step = 0; step < 16; ++step)
        {
            const int cur = host.currentDepth();
            const int acc = std::min(accepted, cur);
            MTPPublicationWitness publication;
            ASSERT_TRUE(MTPPublicationWitness::fromCounts(
                acc + 1 + (acc < cur ? 1 : 0), 0, acc + 1, false, &publication));
            host.recordStep({.requested_depth = cur, .effective_depth = cur,
                .accepted_speculative_prefix = acc, .rollback = acc < cur,
                .newly_emitted_tokens = publication.newlyEmittedTokens(), .publication = publication});
            device[kDeviceGenerationControlLastTransactionEmittedTokenCount] =
                static_cast<int>(publication.newlyEmittedTokens());
            ASSERT_TRUE(record_device_generation_depth_observation(
                acc, acc < cur, false, device.data(), publication));
            EXPECT_EQ(device[kDeviceGenerationControlCurrentDraftDepth], host.currentDepth());
        }
        ++agreed_cases;
    }
    EXPECT_GT(agreed_cases, 0);
}

/** @test Unified Dynamic MTP 2.0 host and device agree across generated and non-generated configs. */
TEST(Test__PrefixMTPConfig, LearnedMTPHoldsAreNotMissingRecommendations)
{
    using namespace sampling_math;
    for (const auto backend : {MTPDepthPolicyBackend::CUDA, MTPDepthPolicyBackend::ROCm})
    for (const bool generated : {false, true})
    {
        MTPRuntimeConfig config;
        config.enabled = true;
        auto &policy = config.depth_policy;
        policy.mode = MTPDepthPolicyMode::Dynamic;
        policy.backend = backend;
        policy.model_class = MTPDepthPolicyModelClass::MoE;
        policy.use_generated_policy = generated;
        policy.initial_depth = 3;
        policy.window_size = policy.min_samples = 1;
        policy.cooldown_steps = 0;
        policy.promote_consecutive_windows = 1;
        MTPDepthController host(resolveMTPDepthPolicyConfig(config), config.draft_tokens, config.verify_mode);
        auto dev_pol = resolveMTPDeviceGenerationDepthPolicy(config);
        dev_pol.enable_per_hop_stopping = false;
        std::array<int, kDeviceGenerationControlCount> device{};
        ASSERT_TRUE(initialize_device_generation_control(1024, 1024, dev_pol, device.data()));
        MTPPublicationWitness publication;
        ASSERT_TRUE(MTPPublicationWitness::fromCounts(4, 0, 4, false, &publication));
        host.recordStep({.requested_depth = policy.initial_depth, .effective_depth = policy.initial_depth,
            .accepted_speculative_prefix = policy.initial_depth, .rollback = false,
            .newly_emitted_tokens = publication.newlyEmittedTokens(), .publication = publication});
        device[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 4;
        ASSERT_TRUE(record_device_generation_depth_observation(
            policy.initial_depth, false, false, device.data(), publication));
        EXPECT_EQ(device[kDeviceGenerationControlCurrentDraftDepth], host.currentDepth());
    }
}

TEST(Test__PrefixMTPConfig, CommandLineCanExplicitlyDisableDefaultPrefixRestore)
{
    ArgvHelper args({"llaminar2", "--no-prefix-cache"});

    auto parser = createOrchestrationConfigParser();
    const auto config = parser->parseArgs(args.argc(), args.argv());

    EXPECT_FALSE(config.prefix_cache.enabled);
    EXPECT_EQ(config.prefix_cache.storage_mode, PrefixCacheStorageMode::Tiered);
    EXPECT_EQ(
        config.prefix_cache.ram_budget_bytes,
        kDefaultPrefixCacheRamBudgetBytes);
    EXPECT_EQ(
        config.prefix_cache.device_budget_bytes,
        kDefaultPrefixCacheDeviceBudgetBytes);
    EXPECT_EQ(
        config.prefix_cache.disk_budget_bytes,
        kDefaultPrefixCacheDiskBudgetBytes);
}

TEST(Test__PrefixMTPConfig, ROCmTopKSmallKPartialBlockOverrideIsValidated)
{
    ScopedEnvVar override_env("LLAMINAR_ROCM_TOPK_SMALLK_PARTIAL_BLOCKS");

    override_env.unset();
    EXPECT_EQ(debugEnv().rocm.topk_smallk_partial_blocks, 0)
        << "Unset ROCm sampler cap should keep the production auto policy.";

    override_env.set("64");
    EXPECT_EQ(debugEnv().rocm.topk_smallk_partial_blocks, 64);

    override_env.set("33");
    EXPECT_EQ(debugEnv().rocm.topk_smallk_partial_blocks, 0)
        << "Unsupported caps should not silently enter the launch policy.";

    override_env.set("128");
    EXPECT_EQ(debugEnv().rocm.topk_smallk_partial_blocks, 128);
}

TEST(Test__PrefixMTPConfig, ValidateIgnoresDepthPolicyWhenMTPDisabled)
{
    OrchestrationConfig config;
    config.mtp.enabled = false;
    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    config.mtp.depth_policy.min_depth = 3;
    config.mtp.depth_policy.max_depth = 1;
    config.mtp.depth_policy.initial_depth = 9;
    config.mtp.depth_policy.promote_consecutive_windows = 0;

    const auto errors = config.validate();

    EXPECT_TRUE(errors.empty())
        << "Disabled MTP must not make no-MTP baselines depend on adaptive-depth knobs";
}

TEST(Test__PrefixMTPConfig, ValidateRejectsInvalidRequestBatchWhenMTPEnabled)
{
    OrchestrationConfig config;
    config.mtp.enabled = true;
    config.mtp.max_request_batch = 0;

    const auto errors = config.validate();

    ASSERT_FALSE(errors.empty());
    EXPECT_NE(errors.front().find("MTP max request batch must be > 0"),
              std::string::npos);
}

TEST(Test__PrefixMTPConfig, ValidateFixedDepthIgnoresAdaptiveOnlyKnobs)
{
    OrchestrationConfig config;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 3;
    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    config.mtp.depth_policy.min_depth = 1;
    config.mtp.depth_policy.max_depth = 0;
    config.mtp.depth_policy.initial_depth = 0;
    config.mtp.depth_policy.promote_consecutive_windows = 0;
    config.mtp.depth_policy.window_size = 0;
    config.mtp.depth_policy.min_samples = 0;

    EXPECT_TRUE(config.validate().empty())
        << "Fixed-depth lanes are normalized to min=max=initial=draft_tokens at controller setup.";

    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    const auto errors = config.validate();
    EXPECT_FALSE(errors.empty())
        << "Dynamic depth must still reject the same invalid adaptive knobs.";
}

/**
 * @test Automatic dynamic MTP spans the complete supported controller range.
 *
 * The parser must preserve the absent maximum as automatic intent, while
 * planning, request admission, and the device controller all resolve that
 * intent to 1--15.  In particular, the unrelated fixed-depth default of one
 * must never collapse a dynamic policy to a degenerate single-depth lane.
 */
TEST(Test__PrefixMTPConfig,
     DynamicDepthWithoutExplicitMaximumResolvesOneThroughFifteen)
{
    ArgvHelper args({
        "llaminar2",
        "--mtp",
        "--mtp-depth-policy", "dynamic",
    });

    auto parser = createOrchestrationConfigParser();
    const auto config = parser->parseArgs(args.argc(), args.argv());

    ASSERT_TRUE(config.validate().empty());
    EXPECT_EQ(config.mtp.draft_tokens, 1)
        << "The fixed-depth field retains its own default.";
    EXPECT_EQ(config.mtp.depth_policy.min_depth, 1);
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 0)
        << "Serialized configuration must preserve automatic intent.";
    EXPECT_EQ(resolveMTPMaximumExecutionDraftDepth(config.mtp), 15);
    EXPECT_EQ(resolveMTPMaximumDraftDepth(config.mtp), 15);

    const auto resolved = resolveMTPDepthPolicyConfig(config.mtp);
    EXPECT_EQ(resolved.min_depth, 1);
    EXPECT_EQ(resolved.max_depth, 15);

    const auto device = resolveMTPDeviceGenerationDepthPolicy(config.mtp);
    EXPECT_TRUE(device.valid());
    EXPECT_EQ(device.minimum_depth, 1);
    EXPECT_EQ(device.maximum_depth, 15);
    EXPECT_GE(device.initial_depth, device.minimum_depth);
    EXPECT_LE(device.initial_depth, device.maximum_depth);
}

/** @test An explicit adaptive ceiling remains authoritative over the default. */
TEST(Test__PrefixMTPConfig, DynamicDepthExplicitMaximumOverridesFullRange)
{
    ArgvHelper args({
        "llaminar2",
        "--mtp",
        "--mtp-depth-policy", "dynamic",
        "--mtp-max-draft-tokens", "3",
    });

    auto parser = createOrchestrationConfigParser();
    const auto config = parser->parseArgs(args.argc(), args.argv());

    ASSERT_TRUE(config.validate().empty());
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 3);
    EXPECT_EQ(resolveMTPMaximumExecutionDraftDepth(config.mtp), 3);
    EXPECT_EQ(resolveMTPDepthPolicyConfig(config.mtp).max_depth, 3);
    EXPECT_EQ(
        resolveMTPDeviceGenerationDepthPolicy(config.mtp).maximum_depth,
        3);
}

TEST(Test__PrefixMTPConfig, PrefixSlotsSurviveTheDocumentAndOlderOnesHaveNone)
{
    const auto parse = [](std::initializer_list<const char *> arguments) {
        ArgvHelper args(arguments);
        return createOrchestrationConfigParser()->parseArgs(args.argc(), args.argv());
    };
    const auto plain = parse({"llaminar2"}), asked = parse({"llaminar2", "--prefix-cache-storage", "device", "--prefix-cache-slots", "6"});
    EXPECT_FALSE(plain.prefix_cache.storage_authored);
    EXPECT_FALSE(plain.prefix_cache.slots);
    EXPECT_TRUE(asked.prefix_cache.storage_authored);
    EXPECT_EQ(asked.prefix_cache.slots, 6);
    for (const auto *config : {&plain, &asked})
    {
        const auto restored = deserializeOrchestrationConfig(serializeOrchestrationConfig(*config));
        EXPECT_EQ(restored.prefix_cache.storage_authored, config->prefix_cache.storage_authored);
        EXPECT_EQ(restored.prefix_cache.slots, config->prefix_cache.slots);
    }
    auto older = nlohmann::json::parse(serializeOrchestrationConfig(asked));
    ASSERT_EQ(older.at("configuration").at("prefix_cache").erase("slots"), 1u);
    ASSERT_EQ(older.at("configuration").at("prefix_cache").erase("storage_authored"), 1u);
    const auto restored = deserializeOrchestrationConfig(older.dump());
    EXPECT_FALSE(restored.prefix_cache.slots);
    EXPECT_FALSE(restored.prefix_cache.storage_authored);
}

TEST(Test__PrefixMTPConfig, ParserAcceptsPrefixCacheAndMTPFlags)
{
    ArgvHelper args({
        "llaminar2",
        "--prefix-cache",
        "--prefix-cache-storage", "ram",
        "--prefix-cache-block-size", "32",
        "--prefix-cache-vram-budget-mb", "128",
        "--prefix-cache-ram-budget-mb", "2048",
        "--prefix-cache-disk-budget-mb", "512",
        "--prefix-cache-disk-dir", "/tmp/llaminar-prefix",
        "--prefix-cache-terminal-state", "on",
        "--prefix-cache-moe-policy", "invalidate-on-rebalance",
        "--mtp",
        "--mtp-draft-tokens", "2",
        "--mtp-graph-capacity-draft-tokens", "15",
        "--mtp-verify-mode", "speculative-sampling",
        "--mtp-sidecar-dense-policy", "tensor-parallel",
        "--mtp-terminal-head-policy", "mirrored-full-vocabulary",
        "--mtp-depth-policy", "dynamic",
        "--mtp-min-draft-tokens", "1",
        "--mtp-max-draft-tokens", "3",
        "--mtp-initial-draft-tokens", "2",
        "--mtp-depth-window", "8",
        "--mtp-depth-min-samples", "4",
        "--mtp-depth-cooldown", "2",
        "--mtp-depth-promote-windows", "3",
        "--mtp-depth-promote-full-accept", "0.70",
        "--mtp-depth-demote-zero-accept", "0.25",
        "--mtp-depth-demote-acceptance", "0.60",
    });

    auto parser = createOrchestrationConfigParser();
    auto config = parser->parseArgs(args.argc(), args.argv());

    EXPECT_TRUE(config.prefix_cache.enabled);
    EXPECT_EQ(config.prefix_cache.storage_mode, PrefixCacheStorageMode::Ram);
    EXPECT_EQ(config.prefix_cache.block_size, 32);
    EXPECT_EQ(config.prefix_cache.device_budget_bytes, 128ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.ram_budget_bytes, 2048ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.disk_budget_bytes, 512ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.disk_dir, "/tmp/llaminar-prefix");
    EXPECT_EQ(config.prefix_cache.terminal_state, PrefixCacheTerminalStateMode::On);
    EXPECT_EQ(config.prefix_cache.moe_policy, PrefixCacheMoEPolicy::InvalidateOnRebalance);

    EXPECT_TRUE(config.mtp.enabled);
    EXPECT_EQ(config.mtp.draft_tokens, 2);
    EXPECT_EQ(config.mtp.graph_capacity_draft_tokens, 15);
    EXPECT_EQ(config.mtp.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_EQ(
        config.mtp.sidecar_dense_policy,
        MTPSidecarDensePolicy::TensorParallel);
    EXPECT_EQ(
        config.mtp.terminal_head_policy,
        MTPTerminalHeadPolicy::MirroredFullVocabulary);
    EXPECT_EQ(config.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
    EXPECT_EQ(config.mtp.depth_policy.min_depth, 1);
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 3);
    EXPECT_EQ(config.mtp.depth_policy.initial_depth, 2);
    EXPECT_EQ(config.mtp.depth_policy.window_size, 8);
    EXPECT_EQ(config.mtp.depth_policy.min_samples, 4);
    EXPECT_EQ(config.mtp.depth_policy.cooldown_steps, 2);
    EXPECT_EQ(config.mtp.depth_policy.promote_consecutive_windows, 3);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.promote_full_accept_rate, 0.70);
    ASSERT_TRUE(config.mtp.depth_policy.demote_zero_accept_rate.has_value());
    EXPECT_DOUBLE_EQ(*config.mtp.depth_policy.demote_zero_accept_rate, 0.25);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.demote_acceptance_rate, 0.60);
}

TEST(Test__PrefixMTPConfig, MTPRequestBatchCapacityResolvesRunnerBatchSize)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.max_request_batch = 4;

    EXPECT_EQ(resolveRuntimeBatchSizeForMTP(/*configured_batch_size=*/1, mtp), 4)
        << "MTP request batching must reserve enough runner-owned per-request state.";
    EXPECT_EQ(resolveRuntimeBatchSizeForMTP(/*configured_batch_size=*/8, mtp), 8)
        << "The general runner batch-size knob still wins when it is larger.";

    mtp.enabled = false;
    EXPECT_EQ(resolveRuntimeBatchSizeForMTP(/*configured_batch_size=*/1, mtp), 1)
        << "Disabled MTP must not quietly inflate normal runner capacity.";
}

TEST(Test__PrefixMTPConfig, MTPGraphCapacityUsesMaximumPolicyDepthAndRequestCount)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 15;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;

    EXPECT_EQ(resolveMTPMaximumDraftDepth(mtp), 15);
    EXPECT_EQ(resolveMTPMaxTargetQueryRows(mtp), 16)
        << "A fixed fifteen-draft transaction owns fifteen comparison rows and one bonus row.";

    mtp.draft_tokens = 3;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    mtp.depth_policy.initial_depth = 3;
    mtp.depth_policy.max_depth = 15;
    EXPECT_EQ(resolveMTPMaximumDraftDepth(mtp), 15)
        << "Graph planning must reserve the promotion ceiling, not only the warm-start depth.";
    EXPECT_EQ(resolveMTPMaxTargetQueryRows(mtp), 16);

    mtp.max_request_batch = 2;
    EXPECT_EQ(resolveMTPMaxTargetQueryRows(mtp), 32)
        << "Request batching flattens one complete target row group per request.";

    mtp.depth_policy.max_depth = 31;
    EXPECT_EQ(resolveMTPMaximumDraftDepth(mtp), 31);
    EXPECT_EQ(resolveMTPMaxTargetQueryRows(mtp), 64)
        << "Sixteen verifier rows are a certification default, not an architectural maximum.";

    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    mtp.draft_tokens = 2;
    mtp.graph_capacity_draft_tokens = 15;
    EXPECT_EQ(resolveMTPMaximumExecutionDraftDepth(mtp), 2)
        << "Retained over-capacity must not widen a fixed execution policy.";
    EXPECT_EQ(resolveMTPMaximumDraftDepth(mtp), 15)
        << "One retained graph family may cover several fixed-depth requests.";
    EXPECT_EQ(resolveMTPMaxTargetQueryRows(mtp), 32)
        << "The retained request-batched verifier shape uses graph capacity.";
}

TEST(Test__PrefixMTPConfig, ValidateRejectsGraphCapacityBelowExecutionPolicy)
{
    OrchestrationConfig config;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 3;
    config.mtp.graph_capacity_draft_tokens = 2;

    const auto errors = config.validate();

    EXPECT_NE(
        std::find_if(
            errors.begin(),
            errors.end(),
            [](const std::string &error)
            {
                return error.find("graph capacity draft tokens must cover") !=
                       std::string::npos;
            }),
        errors.end());
}

TEST(Test__PrefixMTPConfig, RetainedGraphCapacityCoversPrefillAndMTPShapes)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 15;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;

    EXPECT_EQ(resolveRetainedGraphRowCapacity(/*prefill_rows=*/9, mtp), 16)
        << "A small captured-prefill bucket must not truncate depth-fifteen verification.";
    EXPECT_EQ(resolveRetainedGraphRowCapacity(/*prefill_rows=*/32, mtp), 32)
        << "A larger prefill graph already covers the verifier shape.";

    mtp.draft_tokens = 3;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    mtp.depth_policy.initial_depth = 3;
    mtp.depth_policy.max_depth = 15;
    EXPECT_EQ(resolveRetainedGraphRowCapacity(/*prefill_rows=*/9, mtp), 16)
        << "Dynamic planning must reserve the promotion ceiling, not its initial depth.";

    mtp.enabled = false;
    EXPECT_EQ(resolveRetainedGraphRowCapacity(/*prefill_rows=*/9, mtp), 9)
        << "Non-MTP retained graphs preserve their selected prefill capacity.";
}

/**
 * @brief Execution-off services may retain one explicit MTP setup envelope.
 *
 * This is the lifecycle used by a process-resident parity campaign and by a
 * serving process that changes request policy without changing model
 * placement. It must reserve capacity without accidentally enabling MTP.
 */
TEST(Test__PrefixMTPConfig, DisabledExecutionMayRetainMTPGraphCapacity)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = false;
    mtp.draft_tokens = 1;
    mtp.graph_capacity_draft_tokens = 15;

    EXPECT_TRUE(retainsMTPGraphCapacity(mtp));
    EXPECT_EQ(resolveMTPRetainedDraftCapacity(mtp), 15);
    EXPECT_EQ(resolveMTPRetainedTargetQueryRows(mtp), 16);
    EXPECT_EQ(resolveRetainedGraphRowCapacity(/*prefill_rows=*/9, mtp), 16);
    EXPECT_FALSE(mtp.enabled)
        << "retained setup capacity must never select an execution policy";

    const MTPGraphOwnerPlan owner_plan(mtp, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller);
    EXPECT_TRUE(owner_plan.retainsGraphCapacity());
    EXPECT_EQ(owner_plan.draftDepth(), 15);
    EXPECT_EQ(owner_plan.requestCapacity(), 1);
    EXPECT_EQ(owner_plan.verifierRowsPerRequest(), 16);
    EXPECT_EQ(owner_plan.flattenedTargetRows(), 16);
    EXPECT_EQ(owner_plan.sidecarGraphSlots(), 21u);
    EXPECT_EQ(owner_plan.terminalHiddenGraphSlots(), 35u);
    EXPECT_EQ(owner_plan.draftPublicationGraphSlots(), 15u);
    EXPECT_EQ(owner_plan.verifierPreparationGraphSlots(), 32u);
    EXPECT_EQ(owner_plan.directTokenHistoryGraphSlots(), 1u);
    EXPECT_EQ(owner_plan.controllerGraphSlots(), 5u);
    EXPECT_EQ(owner_plan.auxiliaryExecutableSlotCount(), 108u);
    EXPECT_EQ(owner_plan.boundedHelperExecutableSlotCount(), 83u);
    EXPECT_EQ(owner_plan.generalAuxiliaryExecutableSlotCount(), 25u);
}

/** @test Every retained depth/request geometry partitions the same owner set. */
TEST(Test__PrefixMTPConfig, HelperGraphAdmissionTracksRequestScaledVerifierShape)
{
    for (const int depth : {1, 2, 3, 15, 31})
    {
        for (int requests = 1; requests <= 32; ++requests)
        {
            MTPRuntimeConfig config;
            config.graph_capacity_draft_tokens = depth;
            config.max_request_batch = requests;
            const MTPGraphOwnerPlan plan(config, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller);
            size_t expected_helpers = plan.terminalHiddenGraphSlots() +
                                      plan.draftPublicationGraphSlots() +
                                      plan.directTokenHistoryGraphSlots();
            for (int shape_requests = 1; shape_requests <= requests; ++shape_requests)
            {
                const auto executable_class =
                    MTPGraphOwnerPlan::verifierPreparationExecutableClass(shape_requests);
                const bool bounded = 4u * static_cast<size_t>(shape_requests) + 2u <=
                                     GPUGraphMemoryContract::kBoundedFlatHelperMaxNodes;
                EXPECT_EQ(executable_class == GPUGraphExecutableClass::BoundedFlatHelper,
                          bounded);
                if (bounded)
                    expected_helpers += 2u * static_cast<size_t>(depth + 1);
            }
            EXPECT_EQ(plan.boundedHelperExecutableSlotCount(), expected_helpers);
            EXPECT_EQ(plan.generalAuxiliaryExecutableSlotCount() + expected_helpers,
                      plan.auxiliaryExecutableSlotCount());
        }
    }
    EXPECT_THROW((void)MTPGraphOwnerPlan::verifierPreparationExecutableClass(0),
                 std::invalid_argument);
    EXPECT_EQ(MTPGraphOwnerPlan(MTPRuntimeConfig{}, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller).boundedHelperExecutableSlotCount(), 0u);
}

TEST(Test__PrefixMTPConfig,
     TypedRequestPolicyChangesExecutionWithoutChangingPhysicalCapacity)
{
    MTPRuntimeConfig retained;
    retained.enabled = true;
    retained.draft_tokens = 15;
    retained.graph_capacity_draft_tokens = 15;
    retained.max_request_batch = 4;
    retained.sidecar_dense_policy =
        MTPSidecarDensePolicy::ReplicatedPerParticipant;
    retained.terminal_head_policy =
        MTPTerminalHeadPolicy::MirroredFullVocabulary;

    MTPRequestPolicy request;
    request.enabled = true;
    request.draft_tokens = 2;
    request.verify_mode = MTPVerifyMode::Greedy;
    request.depth_policy.mode = MTPDepthPolicyMode::Fixed;

    EXPECT_FALSE(validateMTPRequestPolicy(request, retained).has_value());
    const MTPRuntimeConfig active =
        composeMTPRequestConfig(retained, request);
    EXPECT_TRUE(active.enabled);
    EXPECT_EQ(resolveMTPMaximumExecutionDraftDepth(active), 2);
    EXPECT_EQ(resolveMTPRetainedDraftCapacity(active), 15);
    EXPECT_EQ(active.max_request_batch, retained.max_request_batch);
    EXPECT_EQ(active.sidecar_dense_policy, retained.sidecar_dense_policy);
    EXPECT_EQ(active.terminal_head_policy, retained.terminal_head_policy);

    request.enabled = false;
    const MTPRuntimeConfig disabled =
        composeMTPRequestConfig(retained, request);
    EXPECT_FALSE(disabled.enabled);
    EXPECT_EQ(resolveMTPRetainedDraftCapacity(disabled), 15)
        << "Disabling one request must not retire its reusable graph family";
}

TEST(Test__PrefixMTPConfig,
     TypedRequestPolicyRejectsDepthBeyondRetainedEnvelope)
{
    MTPRuntimeConfig retained;
    retained.enabled = false;
    retained.graph_capacity_draft_tokens = 3;

    MTPRequestPolicy fixed;
    fixed.enabled = true;
    fixed.draft_tokens = 4;
    fixed.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    const auto fixed_error =
        validateMTPRequestPolicy(fixed, retained);
    ASSERT_TRUE(fixed_error.has_value());
    EXPECT_NE(fixed_error->find("exceeds"), std::string::npos);

    MTPRequestPolicy dynamic;
    dynamic.enabled = true;
    dynamic.draft_tokens = 2;
    dynamic.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    dynamic.depth_policy.min_depth = 1;
    dynamic.depth_policy.max_depth = 15;
    dynamic.depth_policy.initial_depth = 2;
    const auto dynamic_error =
        validateMTPRequestPolicy(dynamic, retained);
    ASSERT_TRUE(dynamic_error.has_value());
    EXPECT_NE(dynamic_error->find("exceeds"), std::string::npos);
}

TEST(Test__PrefixMTPConfig,
     TypedRequestPolicyProjectsAllMutableFieldsRoundTrip)
{
    MTPRuntimeConfig source;
    source.enabled = true;
    source.draft_tokens = 3;
    source.verify_mode = MTPVerifyMode::SpeculativeSampling;
    source.require_terminal_hidden_for_full_hit = false;
    source.depth_policy.mode = MTPDepthPolicyMode::Observe;
    source.depth_policy.min_depth = 1;
    source.depth_policy.max_depth = 3;
    source.depth_policy.initial_depth = 2;

    const MTPRequestPolicy policy = makeMTPRequestPolicy(source);
    EXPECT_TRUE(policy.enabled);
    EXPECT_EQ(policy.draft_tokens, 3);
    EXPECT_EQ(policy.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_FALSE(policy.require_terminal_hidden_for_full_hit);
    EXPECT_EQ(policy.depth_policy.mode, MTPDepthPolicyMode::Observe);
    EXPECT_EQ(policy.depth_policy.min_depth, 1);
    EXPECT_EQ(policy.depth_policy.max_depth, 3);
    EXPECT_EQ(policy.depth_policy.initial_depth, 2);
}

/**
 * @brief The request/device policy conversion is exact and backend-neutral.
 */
TEST(Test__PrefixMTPConfig,
     TypedRequestPolicySealsExactDynamicDeviceControllerPolicy)
{
    MTPRuntimeConfig active;
    active.enabled = true;
    active.draft_tokens = 7;
    active.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    active.depth_policy.min_depth = 1;
    active.depth_policy.max_depth = 15;
    active.depth_policy.initial_depth = 7;
    active.depth_policy.window_size = 19;
    active.depth_policy.min_samples = 5;
    active.depth_policy.cooldown_steps = 2;
    active.depth_policy.promote_consecutive_windows = 4;
    active.depth_policy.promote_full_accept_rate = 0.987654;
    active.depth_policy.demote_zero_accept_rate = 0.234567;
    active.depth_policy.demote_acceptance_rate = 0.543210;

    const auto device = resolveMTPDeviceGenerationDepthPolicy(active);
    EXPECT_TRUE(device.valid());
    EXPECT_EQ(
        device.mode,
        sampling_math::DeviceGenerationPolicyMode::Dynamic);
    EXPECT_EQ(device.minimum_depth, 1);
    EXPECT_EQ(device.maximum_depth, 15);
    EXPECT_EQ(device.initial_depth, 7);
    EXPECT_EQ(device.window_size, 19);
    EXPECT_EQ(device.minimum_samples, 5);
    EXPECT_EQ(device.cooldown_steps, 2);
    EXPECT_EQ(device.promote_consecutive_windows, 4);
    EXPECT_EQ(device.promote_full_accept_rate_ppm, 987654);
    EXPECT_EQ(device.demote_zero_accept_rate_ppm, 234567);
    EXPECT_EQ(device.demote_acceptance_rate_ppm, 543210);

    DeviceGenerationAdmissionRequest omitted;
    omitted.request_count = 1;
    omitted.max_new_tokens = 32;
    EXPECT_FALSE(omitted.valid())
        << "An admission may not infer depth policy from retained setup";
    omitted.depth_policy = device;
    EXPECT_TRUE(omitted.valid());
}

/**
 * @brief Unknown host modes remain invalid through the device ABI conversion.
 */
TEST(Test__PrefixMTPConfig,
     TypedRequestPolicyDoesNotNormalizeUnknownDeviceControllerMode)
{
    MTPRuntimeConfig active;
    active.enabled = true;
    active.depth_policy.mode = static_cast<MTPDepthPolicyMode>(99);

    EXPECT_FALSE(resolveMTPDeviceGenerationDepthPolicy(active).valid());
}

TEST(Test__PrefixMTPConfig,
     GraphOwnerPlanScalesEveryRequestIndexedDirectory)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 3;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    mtp.max_request_batch = 2;

    const MTPGraphOwnerPlan owner_plan(mtp, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller);
    EXPECT_EQ(owner_plan.draftDepth(), 3);
    EXPECT_EQ(owner_plan.requestCapacity(), 2);
    EXPECT_EQ(owner_plan.verifierRowsPerRequest(), 4);
    EXPECT_EQ(owner_plan.flattenedTargetRows(), 8);
    EXPECT_EQ(owner_plan.stochasticTargetRows(), 8);
    EXPECT_EQ(owner_plan.stochasticDraftRows(), 6);
    EXPECT_EQ(owner_plan.sidecarKVOnlyBatchRegistryCapacity(), 7u);
    EXPECT_EQ(owner_plan.sidecarGraphSlots(), 13u);
    EXPECT_EQ(owner_plan.genericTerminalHiddenGraphSlots(), 1u);
    EXPECT_EQ(owner_plan.terminalHiddenContiguousRegistryCapacity(), 8u);
    EXPECT_EQ(owner_plan.terminalHiddenDeviceAcceptedRegistryCapacity(), 2u);
    EXPECT_EQ(owner_plan.terminalHiddenRequestTerminalRegistryCapacity(), 2u);
    EXPECT_EQ(owner_plan.terminalHiddenShiftedPrefillRegistryCapacity(), 16u);
    EXPECT_EQ(owner_plan.terminalHiddenGraphSlots(), 29u);
    EXPECT_EQ(owner_plan.draftPublicationGraphSlots(), 6u);
    EXPECT_EQ(owner_plan.verifierPreparationGraphSlots(), 16u);
    EXPECT_EQ(owner_plan.auxiliaryExecutableSlotCount(), 69u);
}

TEST(Test__PrefixMTPConfig,
     DisabledGraphOwnerPlanRetainsOnlyNonGraphSamplingGeometry)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = false;

    const MTPGraphOwnerPlan owner_plan(mtp, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller);
    EXPECT_FALSE(owner_plan.retainsGraphCapacity());
    EXPECT_EQ(owner_plan.directTokenHistoryGraphSlots(), 0u);
    EXPECT_EQ(owner_plan.stochasticTargetRows(), 4);
    EXPECT_EQ(owner_plan.stochasticDraftRows(), 3);
    EXPECT_EQ(owner_plan.auxiliaryExecutableSlotCount(), 0u);
    EXPECT_EQ(owner_plan.sidecarKVOnlyBatchRegistryCapacity(), 0u);
    EXPECT_EQ(owner_plan.terminalHiddenGraphSlots(), 0u);
}

TEST(Test__PrefixMTPConfig, DisabledExecutionRejectsNegativeRetainedCapacity)
{
    OrchestrationConfig config;
    config.mtp.enabled = false;
    config.mtp.graph_capacity_draft_tokens = -1;

    const auto errors = config.validate();
    EXPECT_NE(
        std::find_if(
            errors.begin(),
            errors.end(),
            [](const std::string &error)
            {
                return error.find(
                           "graph capacity draft tokens must be >= 0") !=
                       std::string::npos;
            }),
        errors.end());
}

TEST(Test__PrefixMTPConfig, MTPTerminalHiddenArchiveCoversRequestAndVerifierRows)
{
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 3;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    mtp.max_request_batch = 1;

    EXPECT_EQ(resolveMTPTerminalHiddenRowCapacity(1, mtp), 4)
        << "A scalar fixed-d3 request must retain all four verifier target rows.";
    EXPECT_EQ(resolveMTPTerminalHiddenRowCapacity(8, mtp), 8)
        << "A larger general request batch must still have one terminal row per request.";

    mtp.max_request_batch = 3;
    EXPECT_EQ(resolveMTPTerminalHiddenRowCapacity(8, mtp), 12)
        << "Flattened grouped-verifier rows win when they exceed request capacity.";

    mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    mtp.depth_policy.max_depth = 15;
    EXPECT_EQ(resolveMTPTerminalHiddenRowCapacity(8, mtp), 48)
        << "The archive must reserve dynamic depth's promotion ceiling before capture.";
}

TEST(Test__PrefixMTPConfig, ParserRejectsInvalidPrefixAndMTPEnums)
{
    {
        ArgvHelper args({"llaminar2", "--prefix-cache-storage", "cloud"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    {
        ArgvHelper args({"llaminar2", "--prefix-cache-terminal-state", "maybe"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    for (const char *retired : {"auto", "always"})
    {
        // The retired spellings both meant 'on'; they refuse with a pointer.
        ArgvHelper args({"llaminar2", "--prefix-cache-terminal-state", retired});
        auto parser = createOrchestrationConfigParser();
        try
        {
            parser->parseArgs(args.argc(), args.argv());
            ADD_FAILURE() << retired << " must refuse";
        }
        catch (const std::invalid_argument &e)
        {
            EXPECT_NE(std::string(e.what()).find("'on'"), std::string::npos) << e.what();
        }
    }
    {
        ArgvHelper args({"llaminar2", "--prefix-cache-moe-policy", "reuse-anyway"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    {
        ArgvHelper args({"llaminar2", "--mtp-verify-mode", "oracle"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    {
        ArgvHelper args({"llaminar2", "--mtp-depth-policy", "random-walk"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    {
        ArgvHelper args({"llaminar2", "--mtp-depth-demote-zero-accept", "1.5"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
    {
        ArgvHelper args({"llaminar2", "--mtp-initial-draft-tokens", "-1"});
        auto parser = createOrchestrationConfigParser();
        EXPECT_THROW(parser->parseArgs(args.argc(), args.argv()), std::invalid_argument);
    }
}

TEST(Test__PrefixMTPConfig, ParserAcceptsDynamicDepthZeroBypassPolicy)
{
    ArgvHelper args({
        "llaminar2",
        "--mtp",
        "--mtp-draft-tokens", "3",
        "--mtp-depth-policy", "dynamic",
        "--mtp-min-draft-tokens", "0",
        "--mtp-initial-draft-tokens", "1",
        "--mtp-max-draft-tokens", "3",
    });

    auto parser = createOrchestrationConfigParser();
    auto config = parser->parseArgs(args.argc(), args.argv());

    EXPECT_TRUE(config.mtp.enabled);
    EXPECT_EQ(config.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
    EXPECT_EQ(config.mtp.depth_policy.min_depth, 0);
    EXPECT_EQ(config.mtp.depth_policy.initial_depth, 1);
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 3);
}

TEST(Test__PrefixMTPConfig, YamlSectionsParsePrefixCacheAndMTP)
{
    const std::string yaml = R"yaml(
prefix_cache:
  enabled: true
  storage: device
  block_size: 16
  ram_budget_mb: 1024
  vram_budget_mb: 64
  disk_budget_mb: 128
  disk_dir: "/tmp/prefix"
  terminal_state: off
  moe_policy: disabled
mtp:
  enabled: true
  draft_tokens: 3
  graph_capacity_draft_tokens: 15
  verify_mode: greedy
  terminal_head_policy: mirrored-full-vocabulary
  require_terminal_hidden_for_full_hit: false
  depth_policy: observe
  min_draft_tokens: 1
  max_draft_tokens: 3
  initial_draft_tokens: 2
  depth_window: 12
  depth_min_samples: 6
  depth_cooldown: 3
  depth_promote_windows: 4
  depth_promote_full_accept: 0.8
  depth_demote_zero_accept: 0.2
  depth_demote_acceptance: 0.55
)yaml";

    OrchestrationConfigParser parser;
    auto config = parser.parseYamlString(yaml);

    EXPECT_TRUE(config.prefix_cache.enabled);
    EXPECT_EQ(config.prefix_cache.storage_mode, PrefixCacheStorageMode::Device);
    EXPECT_EQ(config.prefix_cache.block_size, 16);
    EXPECT_EQ(config.prefix_cache.ram_budget_bytes, 1024ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.device_budget_bytes, 64ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.disk_budget_bytes, 128ull * 1024ull * 1024ull);
    EXPECT_EQ(config.prefix_cache.disk_dir, "/tmp/prefix");
    EXPECT_EQ(config.prefix_cache.terminal_state, PrefixCacheTerminalStateMode::Off);
    EXPECT_EQ(config.prefix_cache.moe_policy, PrefixCacheMoEPolicy::Disabled);

    EXPECT_TRUE(config.mtp.enabled);
    EXPECT_EQ(config.mtp.draft_tokens, 3);
    EXPECT_EQ(config.mtp.graph_capacity_draft_tokens, 15);
    EXPECT_EQ(config.mtp.verify_mode, MTPVerifyMode::Greedy);
    EXPECT_EQ(
        config.mtp.terminal_head_policy,
        MTPTerminalHeadPolicy::MirroredFullVocabulary);
    EXPECT_FALSE(config.mtp.require_terminal_hidden_for_full_hit);
    EXPECT_EQ(config.mtp.depth_policy.mode, MTPDepthPolicyMode::Observe);
    EXPECT_EQ(config.mtp.depth_policy.min_depth, 1);
    EXPECT_EQ(config.mtp.depth_policy.max_depth, 3);
    EXPECT_EQ(config.mtp.depth_policy.initial_depth, 2);
    EXPECT_EQ(config.mtp.depth_policy.window_size, 12);
    EXPECT_EQ(config.mtp.depth_policy.min_samples, 6);
    EXPECT_EQ(config.mtp.depth_policy.cooldown_steps, 3);
    EXPECT_EQ(config.mtp.depth_policy.promote_consecutive_windows, 4);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.promote_full_accept_rate, 0.8);
    ASSERT_TRUE(config.mtp.depth_policy.demote_zero_accept_rate.has_value());
    EXPECT_DOUBLE_EQ(*config.mtp.depth_policy.demote_zero_accept_rate, 0.2);
    EXPECT_DOUBLE_EQ(config.mtp.depth_policy.demote_acceptance_rate, 0.55);
}

TEST(Test__PrefixMTPConfig, RuntimeConfigSurvivesPlanRunnerAndGraphCopies)
{
    OrchestrationConfig source;
    source.prefix_cache.enabled = true;
    source.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
    source.prefix_cache.block_size = 24;
    source.prefix_cache.ram_budget_bytes = 99;
    source.prefix_cache.device_budget_bytes = 77;
    source.prefix_cache.disk_budget_bytes = 55;
    source.prefix_cache.disk_dir = "/tmp/unit-prefix";
    source.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::On;
    source.prefix_cache.moe_policy = PrefixCacheMoEPolicy::InvalidateOnRebalance;
    source.mtp.enabled = true;
    source.mtp.draft_tokens = 2;
    source.mtp.graph_capacity_draft_tokens = 15;
    source.mtp.max_request_batch = 4;
    source.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
    source.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    source.mtp.depth_policy.max_depth = 3;
    source.mtp.depth_policy.window_size = 8;
    source.moe_routed_prefill.assignment_window_tokens = 64;
    source.moe_routed_prefill.least_loaded_min_routed_rows = 4096;

    RuntimeConfig runtime = RuntimeConfig::fromOrchestrationConfig(
        source.max_seq_len,
        source.batch_size,
        source.activation_precision,
        source.kv_cache_precision,
        source.fused_attention_backend,
        source.routed_expert_compute_policy,
        source.moe_hot_expert_cache,
        source.moe_routed_prefill,
        source.moe_rebalance,
        source.prefix_cache,
        source.mtp);

    RankExecutionPlan plan;
    plan.runtime = runtime;
    plan.runtime.resident_graph_rows = 2048;
    InferenceRunnerConfig runner_config = InferenceRunnerConfig::fromPlan(plan);
    RankOrchestrator::Config rank_config =
        RankOrchestrator::Config::fromPlan(plan);

    GraphConfig graph_config;
    graph_config.prefix_cache = runner_config.prefix_cache;
    graph_config.mtp = runner_config.mtp;

    EXPECT_EQ(runner_config.moe_routed_prefill.assignment_window_tokens, 64);
    EXPECT_EQ(runner_config.moe_routed_prefill.least_loaded_min_routed_rows,
              4096u);
    EXPECT_EQ(rank_config.moe_routed_prefill.assignment_window_tokens, 64);

    EXPECT_TRUE(graph_config.prefix_cache.enabled);
    EXPECT_EQ(graph_config.prefix_cache.storage_mode, PrefixCacheStorageMode::Ram);
    EXPECT_EQ(graph_config.prefix_cache.block_size, 24);
    EXPECT_EQ(graph_config.prefix_cache.ram_budget_bytes, 99u);
    EXPECT_EQ(graph_config.prefix_cache.device_budget_bytes, 77u);
    EXPECT_EQ(graph_config.prefix_cache.disk_budget_bytes, 55u);
    EXPECT_EQ(graph_config.prefix_cache.disk_dir, "/tmp/unit-prefix");
    EXPECT_EQ(graph_config.prefix_cache.terminal_state, PrefixCacheTerminalStateMode::On);
    EXPECT_EQ(graph_config.prefix_cache.moe_policy, PrefixCacheMoEPolicy::InvalidateOnRebalance);

    EXPECT_TRUE(graph_config.mtp.enabled);
    EXPECT_EQ(graph_config.mtp.draft_tokens, 2);
    EXPECT_EQ(graph_config.mtp.graph_capacity_draft_tokens, 15);
    EXPECT_EQ(graph_config.mtp.max_request_batch, 4);
    EXPECT_EQ(graph_config.mtp.verify_mode, MTPVerifyMode::SpeculativeSampling);
    EXPECT_EQ(graph_config.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
    EXPECT_EQ(graph_config.mtp.depth_policy.max_depth, 3);
    EXPECT_EQ(graph_config.mtp.depth_policy.window_size, 8);
    EXPECT_EQ(runtime.batch_size, 4);
    EXPECT_EQ(runner_config.batch_size, 4);
    EXPECT_EQ(runner_config.activation_seq_len, 2048);
    EXPECT_EQ(rank_config.resident_graph_rows, 2048);
}

TEST(Test__PrefixMTPConfig, ExplanationIncludesResolvedPrefixCacheAndMTPSettings)
{
    OrchestrationConfig config;
    config.prefix_cache.enabled = true;
    config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
    config.prefix_cache.block_size = 24;
    config.prefix_cache.ram_budget_bytes = 99;
    config.prefix_cache.device_budget_bytes = 77;
    config.prefix_cache.disk_budget_bytes = 55;
    config.prefix_cache.disk_dir = "/tmp/unit-prefix";
    config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::On;
    config.prefix_cache.moe_policy = PrefixCacheMoEPolicy::InvalidateOnRebalance;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 2;
    config.mtp.graph_capacity_draft_tokens = 15;
    config.mtp.max_request_batch = 3;
    config.mtp.verify_mode = MTPVerifyMode::Greedy;
    config.mtp.terminal_head_policy =
        MTPTerminalHeadPolicy::MirroredFullVocabulary;
    config.mtp.require_terminal_hidden_for_full_hit = false;
    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Observe;
    config.mtp.depth_policy.max_depth = 3;
    config.mtp.depth_policy.window_size = 8;

    const std::string explanation = config.toString();

    EXPECT_NE(explanation.find("prefix_cache:"), std::string::npos);
    EXPECT_NE(explanation.find("enabled: true"), std::string::npos);
    EXPECT_NE(explanation.find("storage: ram"), std::string::npos);
    EXPECT_NE(explanation.find("block_size: 24"), std::string::npos);
    EXPECT_NE(explanation.find("ram_budget_bytes: 99"), std::string::npos);
    EXPECT_NE(explanation.find("device_budget_bytes: 77"), std::string::npos);
    EXPECT_NE(explanation.find("disk_budget_bytes: 55"), std::string::npos);
    EXPECT_NE(explanation.find("disk_dir: /tmp/unit-prefix"), std::string::npos);
    EXPECT_NE(explanation.find("terminal_state: on"), std::string::npos);
    EXPECT_NE(explanation.find("moe_policy: invalidate-on-rebalance"), std::string::npos);
    EXPECT_NE(explanation.find("mtp:"), std::string::npos);
    EXPECT_NE(explanation.find("draft_tokens: 2"), std::string::npos);
    EXPECT_NE(
        explanation.find("graph_capacity_draft_tokens: 15"),
        std::string::npos);
    EXPECT_NE(explanation.find("max_request_batch: 3"), std::string::npos);
    EXPECT_NE(explanation.find("verify_mode: greedy"), std::string::npos);
    EXPECT_NE(
        explanation.find("terminal_head_policy: mirrored-full-vocabulary"),
        std::string::npos);
    EXPECT_NE(explanation.find("depth_policy: observe"), std::string::npos);
    EXPECT_NE(explanation.find("max_draft_tokens: 3"), std::string::npos);
    EXPECT_NE(explanation.find("depth_window: 8"), std::string::npos);
    EXPECT_NE(explanation.find("require_terminal_hidden_for_full_hit: false"), std::string::npos);
}

/**
 * @brief Every shape-dependent forward family requires eager publication.
 *
 * The serial stochastic oracle intentionally disables MTP while preserving the
 * production phase-split dense policy. This matrix locks in replicated or
 * mirrored decode topology and ExpertOverlay graph families; durable MoE
 * maintenance itself runs through the background RCU authority and does not
 * install a second graph-side Dynamic family.
 */
TEST(Test__PrefixMTPConfig, ShapeDependentForwardPoliciesRequireEagerFamilyManifest)
{
    GraphConfig config;
    config.dense_tp_enabled = true;

    EXPECT_FALSE(config.requiresEagerWorkspaceFamilyManifest());

    config.mtp.enabled = true;
    EXPECT_TRUE(config.requiresEagerWorkspaceFamilyManifest())
        << "CPU stages and captured GPU graphs both retain bound workspace addresses";

    config.mtp.enabled = false;
    config.mtp.graph_capacity_draft_tokens = 15;
    EXPECT_TRUE(config.requiresEagerWorkspaceFamilyManifest())
        << "A capacity-only model context must declare the same graph family as an enabled lease";
    EXPECT_FALSE(config.usesMTPGroupedDecodeEquivalentRows());
    config.compute_all_position_logits = true;
    EXPECT_TRUE(config.usesMTPGroupedDecodeEquivalentRows())
        << "A retained verifier declaration must select production grouped arithmetic even when execution is off";
    config.compute_all_position_logits = false;

    config.mtp.graph_capacity_draft_tokens = 0;
    config.dense_tp_decode_replicated = true;
    EXPECT_TRUE(config.requiresEagerWorkspaceFamilyManifest());

    config.dense_tp_decode_replicated = false;
    config.dense_tp_decode_mirrored_embedding = true;
    EXPECT_TRUE(config.requiresEagerWorkspaceFamilyManifest());

    config.dense_tp_enabled = false;
    EXPECT_FALSE(config.requiresEagerWorkspaceFamilyManifest())
        << "A replicated single-device graph has no phase-split TP topology";

    config.moe.routed_expert_plan =
        std::make_shared<MoERoutedExpertPlacementPlan>();
    config.moe.routed_expert_plan->enabled = true;
    config.moe.routed_expert_plan->topology =
        RoutedExpertPlacementTopology::TieredOverlay;
    EXPECT_TRUE(config.requiresEagerWorkspaceFamilyManifest())
        << "Tiered overlay startup must resolve every participant's initial prepared bank";
}


namespace
{
    /** @brief Borrow a synthetic loaded directory without files, weights, or hardware. */
    class MTPMetadataContext final : public llaminar2::test::MockModelContext
    {
    public:
        /** @brief Keep the caller-owned immutable directory alive for this test scope. */
        explicit MTPMetadataContext(const GGUFModel *directory) : directory_(directory)
        {
            if (directory_) setArchitecture(directory_->architecture);
        }
        /** @return The same original metadata borrow exposed by production ModelContext. */
        const GGUFModel *ggufDirectory() const noexcept override { return directory_; }
    private:
        const GGUFModel *directory_;
    };
}

/** @test Model capabilities, including names with misleading substrings, select the trained class. */
TEST(Test__PrefixMTPConfig, MTPModelClassUsesLoadedExpertGeometry)
{
    auto qfn = llaminar2::test::qwen4MetadataFixture();
    MTPMetadataContext context(&qfn);
    GraphConfig canonical;
    Qwen4ExpGraphConfigBuilder::populateFromDirectory(qfn, canonical);
    ASSERT_TRUE(canonical.isMoE());
    ASSERT_EQ(canonical.moe.num_experts, 512);
    ASSERT_EQ(canonical.moe.top_k, 10);
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(&context), MTPDepthPolicyModelClass::MoE);

    GGUFModel misleading;
    misleading.architecture = "looks_like_moe_but_is_dense";
    MTPMetadataContext dense(&misleading);
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(&dense), MTPDepthPolicyModelClass::Dense);
    misleading.architecture = "ordinary_dense_transformer";
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(&dense), MTPDepthPolicyModelClass::Dense);
    for (const auto suffix : {"expert_count", "expert_used_count"})
        misleading.metadata[misleading.architecture + "." + suffix] =
            llaminar2::test::qwen4Scalar(GGUFValueType::UINT64, uint64_t{0});
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(&dense), MTPDepthPolicyModelClass::Dense);

    GGUFModel unnamed_moe;
    unnamed_moe.architecture = "plain_transformer";
    unnamed_moe.metadata["plain_transformer.expert_count"] =
        llaminar2::test::qwen4Scalar(GGUFValueType::UINT64, uint64_t{512});
    unnamed_moe.metadata["plain_transformer.expert_used_count"] =
        llaminar2::test::qwen4Scalar(GGUFValueType::UINT32, uint32_t{10});
    MTPMetadataContext routed(&unnamed_moe);
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(&routed), MTPDepthPolicyModelClass::MoE);
}

/** @test An explicitly absent model is untrained; present malformed source metadata never becomes Dense. */
TEST(Test__PrefixMTPConfig, MTPModelClassRejectsIncompleteAndInvalidContext)
{
    EXPECT_EQ(resolveMTPDepthPolicyModelClass(nullptr), MTPDepthPolicyModelClass::Any);
    MTPMetadataContext absent_directory(nullptr);
    EXPECT_THROW((void)resolveMTPDepthPolicyModelClass(&absent_directory), std::invalid_argument);
    GGUFModel empty;
    MTPMetadataContext empty_context(&empty);
    EXPECT_THROW((void)resolveMTPDepthPolicyModelClass(&empty_context), std::invalid_argument);

    const auto original = llaminar2::test::qwen4MetadataFixture();
    for (const auto suffix : {"expert_count", "expert_used_count"})
    {
        auto partial = original;
        partial.metadata.erase(std::string("qwen4exp.") + suffix);
        MTPMetadataContext context(&partial);
        EXPECT_THROW((void)resolveMTPDepthPolicyModelClass(&context), std::invalid_argument);
    }
    for (const auto counts : {std::pair{0u, 10u}, std::pair{512u, 0u}, std::pair{512u, 513u}})
    {
        auto invalid = original;
        invalid.metadata["qwen4exp.expert_count"] = llaminar2::test::qwen4Scalar(GGUFValueType::UINT32, counts.first);
        invalid.metadata["qwen4exp.expert_used_count"] = llaminar2::test::qwen4Scalar(GGUFValueType::UINT32, counts.second);
        MTPMetadataContext context(&invalid);
        EXPECT_THROW((void)resolveMTPDepthPolicyModelClass(&context), std::invalid_argument);
    }
    for (const auto value : {
             llaminar2::test::qwen4Scalar(GGUFValueType::INT32, int32_t{-1}),
             llaminar2::test::qwen4Scalar(GGUFValueType::FLOAT32, 512.0f),
             GGUFValue{.type = GGUFValueType::UINT32, .data = {1, 2}}})
    {
        auto invalid = original;
        invalid.metadata["qwen4exp.expert_count"] = value;
        MTPMetadataContext context(&invalid);
        EXPECT_THROW((void)resolveMTPDepthPolicyModelClass(&context), std::invalid_argument);
    }
}

/** @test Real metadata admission preserves authored policy and feeds identical host/device startup decisions. */
TEST(Test__PrefixMTPConfig, MTPModelClassAdmissionPreservesPolicyAndSharesHostDeviceResolver)
{
    const auto qfn = llaminar2::test::qwen4MetadataFixture();
    MTPMetadataContext context(&qfn);
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const auto sampling : {SamplingParams{.temperature = 0.0f},
                               SamplingParams{.temperature = 0.7f, .top_k = 40, .top_p = 0.9f}})
    for (const int ceiling : {3, 15})
    for (const int initial : {0, 1, 3})
    for (const bool generated : {false, true})
    {
        MTPRuntimeConfig retained;
        retained.enabled = true;
        retained.draft_tokens = 3;
        retained.graph_capacity_draft_tokens = ceiling;
        retained.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        retained.depth_policy.min_depth = 1;
        retained.depth_policy.max_depth = ceiling;
        retained.depth_policy.initial_depth = initial;
        retained.depth_policy.use_generated_policy = generated;
        retained.depth_policy.window_size = 19;
        retained.depth_policy.min_samples = 5;
        retained.depth_policy.cooldown_steps = 2;
        retained.depth_policy.promote_consecutive_windows = 4;
        retained.depth_policy.demote_zero_accept_rate = 0.31;
        retained.depth_policy.demote_acceptance_rate = 0.57;
        const auto requested = makeMTPRequestPolicy(retained);
        const auto unbound = resolveMTPSamplingRequestConfig(retained, requested, sampling);
        const auto active = resolveMTPRequestDepthPolicyContext(unbound, device, &context);
        auto expected = unbound;
        expected.depth_policy.backend = device.is_cuda() ? MTPDepthPolicyBackend::CUDA
            : device.is_rocm() ? MTPDepthPolicyBackend::ROCm : MTPDepthPolicyBackend::CPU;
        expected.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        OrchestrationConfig actual_document, expected_document;
        actual_document.mtp = active;
        expected_document.mtp = expected;
        EXPECT_EQ(serializeOrchestrationConfig(actual_document), serializeOrchestrationConfig(expected_document));
        EXPECT_EQ(retained.depth_policy.initial_depth, initial);
        EXPECT_EQ(requested.depth_policy.initial_depth, initial);

        MTPDepthController host(resolveMTPDepthPolicyConfig(active), active.draft_tokens, active.verify_mode);
        const auto device_policy = resolveMTPDeviceGenerationDepthPolicy(active);
        ASSERT_TRUE(device_policy.valid());
        EXPECT_EQ(device_policy.learned.model_class, MTPDepthPolicyModelClass::MoE);
        EXPECT_EQ(device_policy.initial_depth, host.currentDepth());
        EXPECT_EQ(device_policy.minimum_depth, host.minDepth());
        EXPECT_EQ(device_policy.maximum_depth, host.maxDepth());
        EXPECT_EQ(device_policy.maximum_depth, ceiling);
        if (initial > 0)
            EXPECT_EQ(device_policy.initial_depth, initial);
        else if (generated && device.is_rocm())
        {
            const auto mtp2_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
                device_policy.learned.backend, device_policy.learned.model_class,
                device_policy.learned.verify_mode, device_policy.learned.scope);
            EXPECT_TRUE(mtp2_entry.valid);
            EXPECT_EQ(device_policy.initial_depth, std::clamp(mtp2_entry.initial_depth, 1, ceiling));
        }
    }
}


/** @test QFN geometry selects the MoE acceptance threshold while greedy automatic startup stays at three. */
TEST(Test__PrefixMTPConfig, MTPModelClassAdmissionSelectsMoEThresholds)
{
    const auto qfn = llaminar2::test::qwen4MetadataFixture();
    MTPMetadataContext context(&qfn);
    MTPRuntimeConfig authored;
    authored.enabled = true;
    authored.verify_mode = MTPVerifyMode::Greedy;
    authored.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    authored.depth_policy.max_depth = 3;
    authored.graph_capacity_draft_tokens = 3;
    const auto active = resolveMTPRequestDepthPolicyContext(authored, DeviceId::rocm(0), &context);
    const auto device = resolveMTPDeviceGenerationDepthPolicy(active);
    ASSERT_EQ(device.initial_depth, 3);
    const auto mtp2_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
        device.learned.backend, device.learned.model_class,
        device.learned.verify_mode, device.learned.scope);
    EXPECT_TRUE(mtp2_entry.valid);
    EXPECT_GT(mtp2_entry.initial_lambda_tok_per_us, 0.0f);
}

TEST(Test__PrefixMTPConfig, LearnedScopeAdmissionAuthenticatesEveryFrozenScalar)
{
    using namespace sampling_math;
    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 3;
    mtp.graph_capacity_draft_tokens = 15;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    mtp.depth_policy.backend = MTPDepthPolicyBackend::ROCm;
    mtp.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
    mtp.depth_policy.initial_depth = 3;
    mtp.depth_policy.min_depth = 1;
    mtp.depth_policy.max_depth = 15;
    mtp.depth_policy.scope = {MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,
                             4, 1, 15, 2048, 40, 256, 8, 90, 6};
    const auto policy = resolveMTPDeviceGenerationDepthPolicy(mtp);
    EXPECT_EQ(policy.learned.scope, mtp.depth_policy.scope);
    EXPECT_TRUE(policy.valid());
    std::array<int, kDeviceGenerationControlCount> control{};
    ASSERT_TRUE(initialize_device_generation_control(128, 128, policy, control.data()));
    ASSERT_TRUE(device_generation_policy_matches(control.data(), policy));
    const std::array scope_words{
        kDeviceGenerationControlLearnedScopeWidthPolicy,
        kDeviceGenerationControlLearnedScopeTPWidth,
        kDeviceGenerationControlLearnedScopePPStages,
        kDeviceGenerationControlLearnedScopeRetainedDepth,
        kDeviceGenerationControlLearnedScopeHiddenDim,
        kDeviceGenerationControlLearnedScopeMainLayers,
        kDeviceGenerationControlLearnedScopeExpertCount,
        kDeviceGenerationControlLearnedScopeExpertsPerToken,
        kDeviceGenerationControlLearnedScopeComputeCapabilityMajor,
        kDeviceGenerationControlLearnedScopeComputeCapabilityMinor};
    for (const auto word : scope_words)
    {
        auto stale = control;
        ++stale[word];
        EXPECT_FALSE(device_generation_policy_matches(stale.data(), policy));
    }
    // Request selectors cannot author or smuggle immutable scope over the MPI wire.
    auto request = makeMTPRequestPolicy(mtp);
    EXPECT_EQ(request.depth_policy.scope, MTPDepthPolicyScope{});
    request.depth_policy.scope = mtp.depth_policy.scope;
    EXPECT_TRUE(validateMTPRequestPolicy(request, mtp).has_value());
}
