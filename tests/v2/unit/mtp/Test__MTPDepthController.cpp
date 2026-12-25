/**
 * @file Test__MTPDepthController.cpp
 * @brief Device-free proofs of depth admission and measured-policy transitions.
 *
 * Synthetic observations exercise bounds, budget truncation, hysteresis and
 * generated policy independently of model execution. Learned startup tests
 * retain the complete adaptive capacity. Actual compact-publication fixtures prove
 * disjoint target confirmation, reset and unchanged trial ownership. An economical initial depth is not
 * an implicit ceiling. Captured backend tests prove the matching device ABI.
 */
#include <gtest/gtest.h>
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>
#include "execution/mtp/DeviceGenerationContract.h"

#include "execution/mtp/MTPDepthController.h"
#include "execution/mtp/MTPDeviceGenerationPolicy.h"
#include "kernels/common/SamplingMath.h"
#include "execution/mtp/MTPDepthPolicyScopeProjection.h"

using namespace llaminar2;

namespace
{
    /** @brief Build an explicit, untrained policy for transition unit tests. */
    MTPDepthPolicyConfig dynamicConfig(
        int initial_depth,
        int max_depth,
        int window_size = 2,
        int cooldown_steps = 0)
    {
        MTPDepthPolicyConfig config;
        config.mode = MTPDepthPolicyMode::Dynamic;
        config.min_depth = 1;
        config.max_depth = max_depth;
        config.initial_depth = initial_depth;
        config.window_size = window_size;
        config.min_samples = window_size;
        config.cooldown_steps = cooldown_steps;
        config.promote_consecutive_windows = 1;
        config.use_generated_policy = false;
        config.promote_full_accept_rate = 0.75;
        config.demote_zero_accept_rate = 0.30;
        config.demote_acceptance_rate = 0.65;
        return config;
    }

    /** @brief Create one untruncated transaction with an accepted-prefix count. */
    MTPDepthObservation observation(int depth, int accepted_prefix)
    {
        return MTPDepthObservation{
            .requested_depth = depth,
            .effective_depth = depth,
            .accepted_speculative_prefix = accepted_prefix,
            .budget_limited = false,
            .rollback = accepted_prefix < depth,
        };
    }
    /** @brief Real compact reducer plus publication counts for an authored host outcome.
     * @param depth Executed verifier depth. @param prefix Authored accepted prefix.
     * @param incoming Actual already-emitted condition; updated from raw publication.
     * @param budget Positive publication budget, or 0 for the full transaction.
     * @param stop Stop at the first rejected row; requires prefix 0.
     * @return Actual emitted Y and typed publication V, never an inferred mirror.
     */
    MTPDepthObservation committedObservation(int depth,int prefix,bool &incoming,int budget=0,bool stop=false)
    {
        using namespace sampling_math;
        if(stop&&prefix!=0)throw std::logic_error("stop fixture needs first rejected row");
        std::array<int,16> tokens{},flags{};std::array<int,17> output{};
        std::array<int,kSpeculativeBatchMetaCount> meta{};
        for(int i=0;i<16;++i){tokens[i]=1000+i;flags[i]=i<prefix;}
        const int stopped_token=tokens[0];const int rows=budget?budget:depth+1;
        summarize_speculative_verify_batch_at_commit_boundary(111,tokens.data(),flags.data(),depth,
            stop?&stopped_token:nullptr,stop?1:0,2000,1,rows,output.data(),output.size(),meta.data(),nullptr,incoming?1:0);
        if(meta[kSpecBatchMetaOk]!=1)throw std::logic_error("invalid compact fixture");
        MTPPublicationWitness publication;
        const int published=std::min(meta[kSpecBatchMetaTargetVerifierStateCommitCount],rows);
        if(!MTPPublicationWitness::fromCounts(meta[kSpecBatchMetaOutputCount],incoming?1:0,published,
                meta[kSpecBatchMetaStoppedOnOutput]!=0,&publication))throw std::logic_error("invalid publication fixture");
        auto actual=observation(depth,meta[kSpecBatchMetaAcceptedSpeculativePrefix]);
        actual.budget_limited=rows<depth+1;actual.newly_emitted_tokens=publication.newlyEmittedTokens();
        actual.publication=publication;incoming=!publication.modelStopped()&&publication.outgoingDebt();
        return actual;
    }
    /** @return The existing exact cost scope with explicitly authored bounds/start/cadence. */
    MTPDepthPolicyConfig survivalConfig(int initial=5,int minimum=1,int maximum=15)
    {
        auto config=dynamicConfig(initial,maximum,16,8);config.min_samples=4;
        config.min_depth=minimum;config.use_generated_policy=true;
        config.backend=MTPDepthPolicyBackend::ROCm;config.model_class=MTPDepthPolicyModelClass::MoE;
        config.scope={MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,4,1,15,2560,48,512,10,90,6};
        return config;
    }

}

TEST(Test__MTPDepthController, FixedModeIgnoresAdaptiveBounds)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Fixed;
    config.min_depth = 1;
    config.max_depth = 3;
    config.initial_depth = 3;
    config.window_size = 0;
    config.min_samples = 0;
    config.cooldown_steps = -1;
    config.promote_consecutive_windows = 0;

    MTPDepthController controller(config, /*configured_draft_tokens=*/1);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.minDepth(), 1);
    EXPECT_EQ(controller.maxDepth(), 1);

    const auto decision = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    EXPECT_FALSE(decision.evaluated);
    EXPECT_FALSE(decision.changed);
    EXPECT_EQ(decision.reason, MTPDepthDecisionReason::FixedMode);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().windows, 0u);
}

TEST(Test__MTPDepthController, GreedyDynamicDefaultInitialDepthStartsAtDepthTwoWhenAvailable)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.use_generated_policy = false;
    config.min_depth = 1;
    config.max_depth = 3;
    config.initial_depth = 0;
    config.window_size = 16;
    config.min_samples = 4;
    config.cooldown_steps = 0;
    config.promote_consecutive_windows = 3;
    config.promote_full_accept_rate = 1.0;
    config.demote_zero_accept_rate = 0.30;
    config.demote_acceptance_rate = 0.55;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    EXPECT_EQ(controller.currentDepth(), 2)
        << "Greedy dynamic mode should start at depth 2 when the configured "
           "range allows it, staying below the risky deepest lane while "
           "avoiding a short-run learning tax.";
    EXPECT_EQ(controller.minDepth(), 1);
    EXPECT_EQ(controller.maxDepth(), 3);
}

/**
 * @test A direct controller caller gets the full adaptive range by default.
 *
 * This protects non-CLI callers from repeating the historical bug where the
 * automatic maximum inherited configured_draft_tokens=1 and made dynamic mode
 * indistinguishable from fixed depth one.
 */
TEST(Test__MTPDepthController, AutomaticMaximumUsesFullSupportedRange)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.min_depth = 1;
    config.max_depth = 0;
    config.initial_depth = 0;
    config.use_generated_policy = false;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/1,
        MTPVerifyMode::Greedy);

    EXPECT_EQ(controller.minDepth(), 1);
    EXPECT_EQ(controller.maxDepth(), 15);
    EXPECT_EQ(controller.currentDepth(), 2);
}

TEST(Test__MTPDepthController, StochasticDynamicDefaultInitialDepthStartsAtDepthOne)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.use_generated_policy = false;
    config.min_depth = 1;
    config.max_depth = 3;
    config.initial_depth = 0;
    config.window_size = 16;
    config.min_samples = 4;
    config.cooldown_steps = 0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    EXPECT_EQ(controller.currentDepth(), 1)
        << "Stochastic dynamic mode should begin in the cheapest useful lane; "
           "residual rejections cannot carry ready logits, so starting too "
           "deep pays a condition-forward learning tax.";
    EXPECT_EQ(controller.minDepth(), 1);
    EXPECT_EQ(controller.maxDepth(), 3);
}

TEST(Test__MTPDepthController, GeneratedPolicyInitialDepthUsesLearnedMoEGreedyLane)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_depth = 1;
    config.max_depth = 3;
    config.initial_depth = 0;
    config.window_size = 16;
    config.min_samples = 4;
    config.cooldown_steps = 0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    EXPECT_EQ(controller.currentDepth(), 3)
        << "generated hold rows identify the fixed-depth winner, so dynamic "
           "mode should warm-start there instead of probing through d2 first";
}

TEST(Test__MTPDepthController, GeneratedPolicyInitialDepthUsesRelearnedROCmMoEStochasticWinner)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_depth = 1;
    config.max_depth = 0;
    config.initial_depth = 0;
    config.window_size = 16;
    config.min_samples = 4;
    config.cooldown_steps = 0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    const auto mtp2_entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
        config.backend, config.model_class, MTPVerifyMode::SpeculativeSampling, config.scope);
    ASSERT_TRUE(mtp2_entry.valid);
    EXPECT_EQ(controller.currentDepth(), mtp2_entry.initial_depth)
        << "Dynamic MTP 2.0 startup matches the generated live-silicon table";
    EXPECT_EQ(controller.minDepth(), 1);
    EXPECT_EQ(controller.maxDepth(), 15);
}

/** @test Admission follows unified Dynamic MTP 2.0 startup, without replacing explicit intent. */
TEST(Test__MTPDepthController, LearnedStartupSelectionHonorsTableAndExplicitBounds)
{
    struct StartupProbe
    {
        MTPDepthPolicyBackend backend;
        MTPVerifyMode verify_mode;
        MTPVerifierPhysicalWidthPolicy width_policy;
        int tp_width;
    };
    const StartupProbe probes[] = {
        {MTPDepthPolicyBackend::ROCm, MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4},
        {MTPDepthPolicyBackend::ROCm, MTPVerifyMode::SpeculativeSampling, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4},
        {MTPDepthPolicyBackend::CUDA, MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket, 2},
        {MTPDepthPolicyBackend::CUDA, MTPVerifyMode::SpeculativeSampling, MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket, 2},
        {MTPDepthPolicyBackend::CUDA, MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 2},
        {MTPDepthPolicyBackend::CPU, MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 1},
    };
    for (const auto &probe : probes)
    {
        MTPDepthPolicyScope scope;
        if (probe.backend == MTPDepthPolicyBackend::CUDA ||
            probe.backend == MTPDepthPolicyBackend::ROCm)
        {
            scope.verifier_width_policy = probe.width_policy;
            scope.tp_width = probe.tp_width;
            scope.pp_stages = 1;
            scope.retained_depth = 15;
            scope.hidden_dim = 4096;
            scope.main_layers = 48;
            scope.expert_count = 128;
            scope.experts_per_token = 8;
            scope.compute_capability_major = probe.backend == MTPDepthPolicyBackend::CUDA ? 8 : 9;
            scope.compute_capability_minor = 0;
        }
        ASSERT_TRUE(scope.valid());

        const int idx = mtp2::selectGeneratedMTPDynamicPolicy2Index(
            probe.backend, MTPDepthPolicyModelClass::MoE, probe.verify_mode,
            probe.width_policy, probe.tp_width, /*pp_stages=*/1);
        ASSERT_GE(idx, 0);
        const int expected_init = mtp2::lookupGeneratedMTP2InitialDepth(idx);

        MTPDepthPolicyConfig config;
        config.mode = MTPDepthPolicyMode::Dynamic;
        config.use_generated_policy = true;
        config.backend = probe.backend;
        config.model_class = MTPDepthPolicyModelClass::MoE;
        config.scope = scope;
        config.min_depth = 1;
        config.max_depth = 0;
        config.initial_depth = 0;
        MTPDepthController automatic(config, 1, probe.verify_mode);
        EXPECT_EQ(automatic.currentDepth(), expected_init);
        EXPECT_EQ(automatic.minDepth(), 1);
        EXPECT_EQ(automatic.maxDepth(), 15);

        // Authored initialization and fixed execution remain separate intents.
        config.initial_depth = 15;
        MTPDepthController authored(config, 1, probe.verify_mode);
        EXPECT_EQ(authored.currentDepth(), 15);
        config.mode = MTPDepthPolicyMode::Fixed;
        MTPDepthController fixed(config, 2, probe.verify_mode);
        EXPECT_EQ(fixed.currentDepth(), 2);
        EXPECT_EQ(fixed.maxDepth(), 2);

        // A learned startup outside an authored interval must never escape it.
        config.mode = MTPDepthPolicyMode::Dynamic;
        config.initial_depth = 0;
        config.min_depth = 5;
        config.max_depth = 7;
        MTPDepthController bounded(config, 1, probe.verify_mode);
        EXPECT_GE(bounded.currentDepth(), 5);
        EXPECT_LE(bounded.currentDepth(), 7);
        EXPECT_EQ(bounded.maxDepth(), 7);
    }
}

/** @test Healthy stochastic observations promote under Dynamic MTP 2.0 without capping capacity. */
TEST(Test__MTPDepthController, RelearnedROCmStochasticPolicyPromotesAndHoldsWithoutCappingCapacity)
{
    for (const int initial : {1, 2, 3})
    {
        auto config = dynamicConfig(initial, 15);
        config.use_generated_policy = true;
        config.backend = MTPDepthPolicyBackend::ROCm;
        config.model_class = MTPDepthPolicyModelClass::MoE;
        MTPDepthController controller(config, 1, MTPVerifyMode::SpeculativeSampling);
        MTPDepthDecision decision;
        for (int i = 0; i < 6; ++i)
            decision = controller.recordStep(observation(controller.currentDepth(), controller.currentDepth()));
        EXPECT_GE(controller.currentDepth(), initial) << initial;
        EXPECT_LE(controller.currentDepth(), 15) << initial;
        EXPECT_EQ(controller.maxDepth(), 15);
    }
}

TEST(Test__MTPDepthController, DynamicDefaultInitialDepthPreservesDepthZeroBypass)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Dynamic;
    config.min_depth = 0;
    config.max_depth = 3;
    config.initial_depth = 0;
    config.window_size = 16;
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    EXPECT_EQ(controller.currentDepth(), 0)
        << "A min-depth-zero policy is an explicit adaptive bypass request and "
           "must not be silently lifted to the depth-2 warm start.";
    EXPECT_EQ(controller.minDepth(), 0);
    EXPECT_EQ(controller.maxDepth(), 3);
}

TEST(Test__MTPDepthController, DynamicDemotesOnZeroAcceptWindows)
{
    MTPDepthController controller(
        dynamicConfig(/*initial_depth=*/3, /*max_depth=*/3),
        /*configured_draft_tokens=*/3);
    EXPECT_EQ(controller.currentDepth(), 3);

    auto first = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    EXPECT_FALSE(first.evaluated);
    EXPECT_EQ(controller.currentDepth(), 3);

    auto second = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    EXPECT_TRUE(second.evaluated);
    EXPECT_TRUE(second.changed);
    EXPECT_EQ(second.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(second.old_depth, 3);
    EXPECT_EQ(second.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().windows, 1u);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, DynamicEarlyDemotesAfterMinSamplesWithoutFullWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/8,
        /*cooldown_steps=*/0);
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    for (int i = 0; i < 3; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));
        EXPECT_FALSE(decision.evaluated);
        EXPECT_EQ(controller.currentDepth(), 3);
    }

    auto early = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));
    ASSERT_TRUE(early.evaluated);
    ASSERT_TRUE(early.changed);
    EXPECT_EQ(early.reason, MTPDepthDecisionReason::DemoteLowAcceptanceRate);
    EXPECT_EQ(early.window.verifier_runs, 4u);
    EXPECT_EQ(early.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().windows, 1u);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, DynamicHealthyPartialWindowWaitsForFullWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/8,
        /*cooldown_steps=*/0);
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    for (int i = 0; i < 4; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
        EXPECT_FALSE(decision.evaluated);
        EXPECT_EQ(controller.currentDepth(), 3);
    }

    for (int i = 0; i < 3; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
        EXPECT_FALSE(decision.evaluated);
    }

    auto full = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
    ASSERT_TRUE(full.evaluated);
    EXPECT_FALSE(full.changed);
    EXPECT_EQ(full.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(full.window.verifier_runs, 8u);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().windows, 1u);
}

TEST(Test__MTPDepthController, DynamicPromotesOnStableFullAcceptWindows)
{
    auto config = dynamicConfig(/*initial_depth=*/1, /*max_depth=*/2);
    config.promote_consecutive_windows = 1;
    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/2,
        MTPVerifyMode::SpeculativeSampling);

    auto d1a = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    EXPECT_FALSE(d1a.evaluated);
    auto d1b = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    EXPECT_TRUE(d1b.changed);
    EXPECT_EQ(d1b.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(controller.currentDepth(), 2);

    auto d2a = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
    EXPECT_FALSE(d2a.evaluated);
    auto d2b = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
    EXPECT_FALSE(d2b.changed);
    EXPECT_EQ(d2b.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, RequestResetRestoresInitialDepthAndForgetsAdaptiveHistory)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/2,
        /*cooldown_steps=*/0);
    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    ASSERT_FALSE(
        controller.recordStep(
            observation(/*depth=*/1, /*accepted_prefix=*/1))
            .evaluated);
    const auto promotion =
        controller.recordStep(
            observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(promotion.changed);
    ASSERT_EQ(controller.currentDepth(), 2);
    ASSERT_EQ(controller.stats().promotions, 1u);

    /*
     * A new request must not inherit either the selected depth or the partial
     * policy evidence that selected it.  Prefix restore and ordinary prefill
     * both rely on this exact reset contract.
     */
    controller.reset();

    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.requestedDepthForStep(), 1);
    EXPECT_EQ(controller.stats().windows, 0u);
    EXPECT_EQ(controller.stats().updates, 0u);
    EXPECT_EQ(controller.stats().promotions, 0u);
    EXPECT_EQ(controller.stats().demotions, 0u);
    EXPECT_EQ(controller.stats().observe_recommendations, 0u);

    const auto first_new_request_observation =
        controller.recordStep(
            observation(/*depth=*/1, /*accepted_prefix=*/1));
    EXPECT_FALSE(first_new_request_observation.evaluated)
        << "Reset must discard the preceding request's partial/full window";
    EXPECT_EQ(controller.currentDepth(), 1);
}

TEST(Test__MTPDepthController, DynamicPromotesPerfectProbeAfterMinSamples)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/16,
        /*cooldown_steps=*/0);
    config.min_samples = 4;
    config.promote_consecutive_windows = 3;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    for (int i = 0; i < 3; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
        EXPECT_FALSE(decision.evaluated);
        EXPECT_EQ(controller.currentDepth(), 1);
    }

    auto promote = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(promote.evaluated);
    ASSERT_TRUE(promote.changed);
    EXPECT_EQ(promote.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(promote.window.verifier_runs, 4u);
    EXPECT_EQ(promote.old_depth, 1);
    EXPECT_EQ(promote.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyDoesNotPromoteWithoutBackendMatch)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::Any;
    config.min_samples = 4;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    /*
     * Dynamic MTP 2.0 binds a universal catch-all entry for Any backend;
     * disabling use_generated_policy retains the conservative handwritten hold.
     */
    config.use_generated_policy = false;
    MTPDepthController fallback(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);
    fallback.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    fallback.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    fallback.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto hold = fallback.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));

    ASSERT_TRUE(hold.evaluated);
    EXPECT_FALSE(hold.changed);
    EXPECT_EQ(hold.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(hold.old_depth, 1);
    EXPECT_EQ(hold.new_depth, 1);
    EXPECT_EQ(fallback.currentDepth(), 1);
    EXPECT_EQ(fallback.stats().promotions, 0u);
    (void)controller;
}

TEST(Test__MTPDepthController, GeneratedPolicyPromotesCUDAStochasticDepthOneToBestDepth)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::CUDA;
    config.model_class = MTPDepthPolicyModelClass::Dense;
    config.min_samples = 4;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    /*
     * CUDA dense stochastic fixed-depth evidence shows depth 3 is profitable
     * from a healthy depth-1 window.  The generated policy should allow that
     * first climb without waiting for the handwritten perfect-window fallback.
     */
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto promote = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));

    ASSERT_TRUE(promote.evaluated);
    ASSERT_TRUE(promote.changed);
    EXPECT_EQ(promote.reason, MTPDepthDecisionReason::GeneratedPolicyPromote);
    EXPECT_EQ(promote.old_depth, 1);
    EXPECT_EQ(promote.new_depth, 3)
        << "generated policy rows target the empirically best fixed-depth lane, "
           "not merely the next deeper lane";
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyPromotesHealthyStochasticDepthTwo)
{
    auto config = dynamicConfig(
        /*initial_depth=*/2,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::CUDA;
    config.model_class = MTPDepthPolicyModelClass::Dense;
    config.min_samples = 4;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    for (int i = 0; i < 3; ++i)
        controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
    auto promote = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));

    ASSERT_TRUE(promote.evaluated);
    ASSERT_TRUE(promote.changed);
    EXPECT_EQ(promote.reason, MTPDepthDecisionReason::GeneratedPolicyPromote);
    EXPECT_EQ(promote.old_depth, 2);
    EXPECT_EQ(promote.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyPromotesROCmMoEGreedyAtMoEThreshold)
{
    auto config = dynamicConfig(
        /*initial_depth=*/2,
        /*max_depth=*/3,
        /*window_size=*/5,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_samples = 5;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    /*
     * ROCm MoE greedy fixed-depth evidence shows depth 3 is the best lane even
     * when depth-2 acceptance is below the dense ROCm promotion threshold.
     * The generated MoE-specific row should climb without weakening dense.
     */
    for (int i = 0; i < 4; ++i)
        controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
    auto promote = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));

    ASSERT_TRUE(promote.evaluated);
    ASSERT_TRUE(promote.changed);
    EXPECT_EQ(promote.reason, MTPDepthDecisionReason::GeneratedPolicyPromote);
    EXPECT_EQ(promote.old_depth, 2);
    EXPECT_EQ(promote.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyDemotesWeakStochasticDepthTwo)
{
    auto config = dynamicConfig(
        /*initial_depth=*/2,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::Dense;
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    auto demote = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));

    ASSERT_TRUE(demote.evaluated);
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(demote.reason, MTPDepthDecisionReason::GeneratedPolicyDemote);
    EXPECT_EQ(demote.old_depth, 2);
    EXPECT_EQ(demote.new_depth, 1);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyDemotesWeakDepthThree)
{
    auto config = dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/16,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::Dense;
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    for (int i = 0; i < 3; ++i)
        controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));
    auto demote = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));

    ASSERT_TRUE(demote.evaluated);
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(demote.reason, MTPDepthDecisionReason::GeneratedPolicyDemote);
    EXPECT_EQ(demote.old_depth, 3);
    EXPECT_EQ(demote.new_depth, 1)
        << "generated policy rows can demote directly to the empirically best "
           "fixed-depth lane";
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedPolicyHoldPinsBestMoEGreedyLane)
{
    auto config = dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_samples = 4;
    config.promote_full_accept_rate = 1.0;
    config.demote_acceptance_rate = 0.90;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    /*
     * ROCm MoE greedy fixed-depth evidence says depth 3 is the best steady
     * lane at roughly this acceptance level.  A generated hold row should
     * suppress an otherwise eager handwritten low-acceptance demotion.
     */
    controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
    controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
    controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/2));
    auto hold = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));

    ASSERT_TRUE(hold.evaluated);
    EXPECT_FALSE(hold.changed);
    EXPECT_EQ(hold.reason, MTPDepthDecisionReason::GeneratedPolicyHold);
    EXPECT_EQ(hold.old_depth, 3);
    EXPECT_EQ(hold.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().demotions, 0u);
}

/**
 * @test Clipped/budget-limited transactions never advance or clear Dynamic MTP 2.0 state.
 */
TEST(Test__MTPDepthController, LearnedHoldPreservesFullWindowCadence)
{
    for (const int maximum_depth : {3, 15})
    {
        SCOPED_TRACE(maximum_depth);
        auto config = dynamicConfig(/*initial_depth=*/3, maximum_depth,
                                    /*window_size=*/16, /*cooldown_steps=*/8);
        config.min_samples = 4;
        config.use_generated_policy = true;
        config.backend = MTPDepthPolicyBackend::CPU;
        config.model_class = MTPDepthPolicyModelClass::MoE;
        MTPDepthController controller(config, /*configured_draft_tokens=*/15,
                                      MTPVerifyMode::SpeculativeSampling);

        for (int step = 0; step < 8; ++step)
        {
            const uint64_t windows_before = controller.stats().windows;
            const int depth_before = controller.currentDepth();
            auto clipped = observation(depth_before, /*accepted_prefix=*/0);
            clipped.budget_limited = true;
            const auto ignored = controller.recordStep(clipped);
            EXPECT_FALSE(ignored.evaluated);
            EXPECT_EQ(ignored.reason, MTPDepthDecisionReason::BudgetLimited);
            EXPECT_EQ(controller.stats().windows, windows_before);
            EXPECT_EQ(controller.currentDepth(), depth_before);

            const auto decision = controller.recordStep(observation(depth_before, depth_before));
            EXPECT_GE(controller.currentDepth(), 1);
            EXPECT_LE(controller.currentDepth(), maximum_depth);
            (void)decision;
        }
    }
}

TEST(Test__MTPDepthController, GeneratedBestDepthWaitsForFullWindowBeforeNoisyDemotion)
{
    auto config = dynamicConfig(
        /*initial_depth=*/0,
        /*max_depth=*/3,
        /*window_size=*/16,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    ASSERT_EQ(controller.currentDepth(), 3);
    // Repeated zero-accept observations demote smoothly under Dynamic MTP 2.0.
    for (int i = 0; i < 8; ++i)
        controller.recordStep(observation(controller.currentDepth(), /*accepted_prefix=*/0));
    EXPECT_LT(controller.currentDepth(), 3);
    EXPECT_GE(controller.currentDepth(), 1);
    EXPECT_GE(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, GeneratedBestDepthGraceCoversObservedROCmMoEGreedyWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/0,
        /*max_depth=*/3,
        /*window_size=*/16,
        /*cooldown_steps=*/0);
    config.use_generated_policy = true;
    config.backend = MTPDepthPolicyBackend::ROCm;
    config.model_class = MTPDepthPolicyModelClass::MoE;
    config.min_samples = 4;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::Greedy);

    ASSERT_EQ(controller.currentDepth(), 3);
    const int accepted_prefixes[] = {
        0, 2, 1, 3,
        0, 2, 1, 3,
        0, 2, 1, 0,
        2, 0, 2, 0,
    };
    for (int accepted_prefix : accepted_prefixes)
    {
        const int d = controller.currentDepth();
        controller.recordStep(observation(d, std::min(d, accepted_prefix)));
    }
    EXPECT_GE(controller.currentDepth(), 1);
    EXPECT_LE(controller.currentDepth(), 3);
}

TEST(Test__MTPDepthController, GeneratedPolicyDoesNotAffectFixedMode)
{
    MTPDepthPolicyConfig config;
    config.mode = MTPDepthPolicyMode::Fixed;
    config.use_generated_policy = true;
    config.min_depth = 1;
    config.max_depth = 3;
    config.initial_depth = 3;
    config.window_size = 1;
    config.min_samples = 1;
    config.cooldown_steps = 0;

    MTPDepthController controller(config, /*configured_draft_tokens=*/1);
    auto decision = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));

    EXPECT_FALSE(decision.evaluated);
    EXPECT_FALSE(decision.changed);
    EXPECT_EQ(decision.reason, MTPDepthDecisionReason::FixedMode);
    EXPECT_EQ(controller.currentDepth(), 1);
}

TEST(Test__MTPDepthController, DynamicCanDemoteToZeroBypassAndProbeAfterCooldown)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/2);
    config.min_depth = 0;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.requestedDepthForStep(), 1);

    auto demote = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(demote.evaluated);
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(demote.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(demote.old_depth, 1);
    EXPECT_EQ(demote.new_depth, 0);
    EXPECT_EQ(controller.currentDepth(), 0);
    EXPECT_EQ(controller.requestedDepthForStep(), 0);

    auto bypass1 = controller.recordBypassStep();
    EXPECT_FALSE(bypass1.evaluated);
    EXPECT_FALSE(bypass1.changed);
    EXPECT_EQ(bypass1.reason, MTPDepthDecisionReason::DepthZeroBypass);
    EXPECT_EQ(controller.requestedDepthForStep(), 0);

    auto bypass2 = controller.recordBypassStep();
    EXPECT_EQ(bypass2.reason, MTPDepthDecisionReason::DepthZeroBypass);
    EXPECT_EQ(controller.requestedDepthForStep(), 1)
        << "after the cooldown, depth zero should probe with one draft token";

    auto failed_probe = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(failed_probe.evaluated);
    EXPECT_FALSE(failed_probe.changed);
    EXPECT_EQ(failed_probe.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(controller.currentDepth(), 0);
    EXPECT_EQ(controller.requestedDepthForStep(), 0)
        << "a failed probe should return to cooldown before probing again";

    controller.recordBypassStep();
    controller.recordBypassStep();

    auto successful_probe = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(successful_probe.evaluated);
    ASSERT_TRUE(successful_probe.changed);
    EXPECT_EQ(successful_probe.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(successful_probe.old_depth, 0);
    EXPECT_EQ(successful_probe.new_depth, 1);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().demotions, 1u);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, DynamicHoldsHealthyDepthOneWindowBeforeZeroBypass)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.min_depth = 0;
    config.min_samples = 4;

    MTPDepthController mixed(config, /*configured_draft_tokens=*/3);
    mixed.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    mixed.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    mixed.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto mixed_window = mixed.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(mixed_window.evaluated);
    EXPECT_FALSE(mixed_window.changed);
    EXPECT_EQ(mixed_window.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(mixed.currentDepth(), 1);

    MTPDepthController all_zero(config, /*configured_draft_tokens=*/3);
    for (int i = 0; i < 3; ++i)
    {
        auto decision = all_zero.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
        EXPECT_FALSE(decision.evaluated);
    }

    auto demote = all_zero.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(demote.evaluated);
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(demote.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(demote.old_depth, 1);
    EXPECT_EQ(demote.new_depth, 0);
    EXPECT_EQ(all_zero.currentDepth(), 0);
}

TEST(Test__MTPDepthController, DynamicKeepsDepthOneOnLowButNonzeroAcceptance)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.min_depth = 0;
    config.min_samples = 4;
    /*
     * Keep the zero-accept threshold above this 50% zero-accept window so the
     * regression isolates low acceptance.  Depth 1 should remain active unless
     * the dedicated zero-acceptance bypass signal fires.
     */
    config.demote_zero_accept_rate = 0.75;
    config.demote_acceptance_rate = 0.75;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto hold = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));

    ASSERT_TRUE(hold.evaluated);
    EXPECT_FALSE(hold.changed);
    EXPECT_EQ(hold.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(hold.old_depth, 1);
    EXPECT_EQ(hold.new_depth, 1);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().demotions, 0u);
}

TEST(Test__MTPDepthController, DynamicSlowlyExploresFromHealthyNonPerfectFloorWindows)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/2,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;
    config.promote_full_accept_rate = 0.50;
    config.demote_acceptance_rate = 0.45;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto first_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(first_window.evaluated);
    EXPECT_FALSE(first_window.changed);
    EXPECT_EQ(first_window.reason, MTPDepthDecisionReason::PromotionHysteresisActive);
    EXPECT_EQ(controller.currentDepth(), 1);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto second_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(second_window.evaluated);
    ASSERT_TRUE(second_window.changed);
    EXPECT_EQ(second_window.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(second_window.old_depth, 1);
    EXPECT_EQ(second_window.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
}

TEST(Test__MTPDepthController, DynamicDefaultFloorHoldsOnNonPerfectWindows)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;
    config.promote_full_accept_rate = 1.0;
    config.demote_acceptance_rate = 0.55;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    /*
     * This is profitable enough to keep depth 1 alive, but it is not strong
     * enough to pay for deeper probes under the production default.  The
     * default benchmark prompt often looks like this: d1 can win, while
     * probing d2/d3 spends more sidecar and verifier work than it earns.
     */
    for (int window = 0; window < 2; ++window)
    {
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
        auto decision = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
        ASSERT_TRUE(decision.evaluated);
        EXPECT_FALSE(decision.changed);
        EXPECT_EQ(decision.reason, MTPDepthDecisionReason::Hold);
        EXPECT_EQ(controller.currentDepth(), 1);
    }
    EXPECT_EQ(controller.stats().promotions, 0u);
}

TEST(Test__MTPDepthController, DynamicDoesNotExploreFromUnhealthyFloorWindows)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/2,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;
    config.promote_full_accept_rate = 1.0;
    config.demote_acceptance_rate = 0.75;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto first_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(first_window.evaluated);
    EXPECT_FALSE(first_window.changed);
    EXPECT_EQ(first_window.reason, MTPDepthDecisionReason::Hold);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto second_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(second_window.evaluated);
    EXPECT_FALSE(second_window.changed);
    EXPECT_EQ(second_window.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().promotions, 0u);
}

TEST(Test__MTPDepthController, DynamicRequiresConsecutivePromotableWindows)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/2,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;
    config.promote_full_accept_rate = 0.75;

    MTPDepthController controller(config, /*configured_draft_tokens=*/2);

    for (int i = 0; i < 3; ++i)
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto first_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(first_window.evaluated);
    EXPECT_FALSE(first_window.changed);
    EXPECT_EQ(first_window.reason, MTPDepthDecisionReason::PromotionHysteresisActive);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().promotions, 0u);

    for (int i = 0; i < 3; ++i)
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto second_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(second_window.evaluated);
    ASSERT_TRUE(second_window.changed);
    EXPECT_EQ(second_window.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(second_window.old_depth, 1);
    EXPECT_EQ(second_window.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, DynamicPromotionStreakResetsAfterBadWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/2,
        /*window_size=*/1,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(config, /*configured_draft_tokens=*/2);

    auto first_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(first_window.evaluated);
    EXPECT_EQ(first_window.reason, MTPDepthDecisionReason::Hold);

    auto fresh_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(fresh_window.evaluated);
    EXPECT_TRUE(fresh_window.changed);
    EXPECT_EQ(fresh_window.reason, MTPDepthDecisionReason::PromoteFullAcceptRate)
        << "a perfect fresh probe may still promote immediately when the "
           "destination depth has not been rejected";
    EXPECT_EQ(controller.currentDepth(), 2);

    auto demote_to_one = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    ASSERT_TRUE(demote_to_one.evaluated);
    ASSERT_TRUE(demote_to_one.changed);
    EXPECT_EQ(demote_to_one.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(controller.currentDepth(), 1);

    auto restart_window = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/0));
    ASSERT_TRUE(restart_window.evaluated);
    EXPECT_FALSE(restart_window.changed);
    EXPECT_EQ(restart_window.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().promotions, 1u);
}

TEST(Test__MTPDepthController, DefaultHysteresisHoldsAfterMiddlingAcceptanceWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/4,
        /*cooldown_steps=*/0);
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    for (int i = 0; i < 3; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));
        EXPECT_FALSE(decision.evaluated);
    }
    auto demote = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/1));
    ASSERT_TRUE(demote.evaluated);
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(demote.reason, MTPDepthDecisionReason::DemoteLowAcceptanceRate);
    EXPECT_EQ(controller.currentDepth(), 2);

    for (int i = 0; i < 3; ++i)
    {
        auto decision = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
        EXPECT_FALSE(decision.evaluated);
    }
    auto hold = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/1));
    ASSERT_TRUE(hold.evaluated);
    EXPECT_FALSE(hold.changed);
    EXPECT_EQ(hold.reason, MTPDepthDecisionReason::Hold);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().promotions, 0u);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, DynamicProbeCanContinueToConfiguredMaximumAfterFullAcceptance)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/4,
        /*window_size=*/2,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 1;

    MTPDepthController controller(config, /*configured_draft_tokens=*/4);

    /*
     * Depth 1 is perfect, so the controller first promotes to the normal
     * intermediate probe depth 2.
     */
    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto promote_to_two = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(promote_to_two.changed);
    ASSERT_EQ(promote_to_two.new_depth, 2);

    /*
     * With a generic 1..4 policy, depth 3 is still an intermediate lane.  An
     * ambiguous weak depth-2 window may probe it once before settling downward.
     */
    controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/1));
    auto probe_three = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    ASSERT_TRUE(probe_three.evaluated);
    ASSERT_TRUE(probe_three.changed);
    EXPECT_EQ(probe_three.reason, MTPDepthDecisionReason::ProbeHigherBeforeDemote);
    EXPECT_EQ(probe_three.old_depth, 2);
    EXPECT_EQ(probe_three.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().promotions, 2u);
    EXPECT_EQ(controller.stats().demotions, 0u);

    controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
    auto promote_to_four =
        controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/3));
    ASSERT_TRUE(promote_to_four.evaluated);
    EXPECT_TRUE(promote_to_four.changed);
    EXPECT_EQ(promote_to_four.reason,
              MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(promote_to_four.new_depth, 4);
    EXPECT_EQ(controller.currentDepth(), 4);
}

TEST(Test__MTPDepthController, DynamicDemotesInsteadOfProbingOnCatastrophicZeroAcceptWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/2,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 1;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    auto promote_to_two = controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(promote_to_two.changed);
    ASSERT_EQ(controller.currentDepth(), 2);

    controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    auto demote_to_one = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    ASSERT_TRUE(demote_to_one.evaluated);
    ASSERT_TRUE(demote_to_one.changed);
    EXPECT_EQ(demote_to_one.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(demote_to_one.old_depth, 2);
    EXPECT_EQ(demote_to_one.new_depth, 1)
        << "a clearly bad depth-2 window should not pay for a depth-3 probe";
    EXPECT_EQ(controller.currentDepth(), 1);
    EXPECT_EQ(controller.stats().promotions, 1u);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, DynamicRequiresFreshHysteresisBeforeRetryingRejectedDepth)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/2,
        /*window_size=*/1,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 2;

    MTPDepthController controller(config, /*configured_draft_tokens=*/2);

    ASSERT_EQ(controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1)).new_depth, 2);
    auto reject_two = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    ASSERT_EQ(reject_two.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(reject_two.old_depth, 2);
    EXPECT_EQ(reject_two.new_depth, 1);
    EXPECT_EQ(controller.currentDepth(), 1);

    auto first_fresh_full_accept =
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(first_fresh_full_accept.evaluated);
    EXPECT_FALSE(first_fresh_full_accept.changed);
    EXPECT_EQ(first_fresh_full_accept.reason, MTPDepthDecisionReason::PromotionHysteresisActive)
        << "retrying a rejected depth should require the configured hysteresis";
    EXPECT_EQ(controller.currentDepth(), 1);

    auto second_fresh_full_accept =
        controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1));
    ASSERT_TRUE(second_fresh_full_accept.changed);
    EXPECT_EQ(second_fresh_full_accept.reason, MTPDepthDecisionReason::PromoteFullAcceptRate);
    EXPECT_EQ(second_fresh_full_accept.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
}

TEST(Test__MTPDepthController, DynamicCanProbeConfiguredMaximumOnAmbiguousIntermediateWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 1;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    ASSERT_EQ(controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1)).new_depth, 2);

    auto weak_two_with_higher_probe =
        controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/1));
    ASSERT_TRUE(weak_two_with_higher_probe.evaluated);
    EXPECT_TRUE(weak_two_with_higher_probe.changed);
    EXPECT_EQ(weak_two_with_higher_probe.reason,
              MTPDepthDecisionReason::ProbeHigherBeforeDemote);
    EXPECT_EQ(weak_two_with_higher_probe.old_depth, 2);
    EXPECT_EQ(weak_two_with_higher_probe.new_depth, 3)
        << "The configured maximum is a real candidate, not a reserved depth-three sentinel.";
    EXPECT_EQ(controller.currentDepth(), 3);
}

TEST(Test__MTPDepthController, DynamicDemotesConfiguredMaximumAfterFailedProbe)
{
    auto config = dynamicConfig(
        /*initial_depth=*/1,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 1;

    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    ASSERT_EQ(controller.recordStep(observation(/*depth=*/1, /*accepted_prefix=*/1)).new_depth, 2);

    auto weak_but_nonzero_two =
        controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/1));
    ASSERT_TRUE(weak_but_nonzero_two.evaluated);
    EXPECT_TRUE(weak_but_nonzero_two.changed);
    EXPECT_EQ(weak_but_nonzero_two.reason,
              MTPDepthDecisionReason::ProbeHigherBeforeDemote);
    EXPECT_EQ(weak_but_nonzero_two.old_depth, 2);
    EXPECT_EQ(weak_but_nonzero_two.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);

    auto zero_three =
        controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    ASSERT_TRUE(zero_three.evaluated);
    ASSERT_TRUE(zero_three.changed);
    EXPECT_EQ(zero_three.reason, MTPDepthDecisionReason::DemoteZeroAcceptRate);
    EXPECT_EQ(zero_three.old_depth, 3);
    EXPECT_EQ(zero_three.new_depth, 2);
    EXPECT_EQ(controller.currentDepth(), 2);
}

TEST(Test__MTPDepthController, DynamicFallbackEntersConfiguredMaximumOnPerfectLowerWindow)
{
    auto config = dynamicConfig(
        /*initial_depth=*/2,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/0);
    config.promote_consecutive_windows = 1;
    config.promote_full_accept_rate = 1.0;

    MTPDepthController controller(
        config,
        /*configured_draft_tokens=*/3,
        MTPVerifyMode::SpeculativeSampling);

    auto perfect_two =
        controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/2));
    ASSERT_TRUE(perfect_two.evaluated);
    EXPECT_TRUE(perfect_two.changed);
    EXPECT_EQ(perfect_two.reason, MTPDepthDecisionReason::PromoteFullAcceptRate)
        << "A perfect lower-depth window must be allowed to explore the configured maximum.";
    EXPECT_EQ(perfect_two.old_depth, 2);
    EXPECT_EQ(perfect_two.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
}

TEST(Test__MTPDepthController, CooldownPreventsImmediateOscillation)
{
    MTPDepthController controller(dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/2),
        /*configured_draft_tokens=*/3);

    auto demote = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    ASSERT_TRUE(demote.changed);
    EXPECT_EQ(controller.currentDepth(), 2);

    auto cooldown = controller.recordStep(observation(/*depth=*/2, /*accepted_prefix=*/0));
    EXPECT_TRUE(cooldown.evaluated);
    EXPECT_FALSE(cooldown.changed);
    EXPECT_EQ(cooldown.reason, MTPDepthDecisionReason::CooldownActive);
    EXPECT_EQ(controller.currentDepth(), 2);
    EXPECT_EQ(controller.stats().demotions, 1u);
}

TEST(Test__MTPDepthController, ObserveRecommendsWithoutChangingDepth)
{
    auto config = dynamicConfig(/*initial_depth=*/3, /*max_depth=*/3);
    config.mode = MTPDepthPolicyMode::Observe;
    MTPDepthController controller(config, /*configured_draft_tokens=*/3);

    controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    auto decision = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    EXPECT_TRUE(decision.evaluated);
    EXPECT_FALSE(decision.changed);
    EXPECT_TRUE(decision.observe_recommendation);
    EXPECT_EQ(decision.recommended_depth, 2);
    EXPECT_EQ(decision.new_depth, 3);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().observe_recommendations, 1u);
}

TEST(Test__MTPDepthController, BudgetLimitedStepsDoNotTeachPolicy)
{
    MTPDepthController controller(dynamicConfig(
        /*initial_depth=*/3,
        /*max_depth=*/3,
        /*window_size=*/1,
        /*cooldown_steps=*/0),
        /*configured_draft_tokens=*/3);

    auto budget = controller.recordStep(MTPDepthObservation{
        .requested_depth = 3,
        .effective_depth = 1,
        .accepted_speculative_prefix = 0,
        .budget_limited = true,
        .rollback = false,
    });
    EXPECT_FALSE(budget.evaluated);
    EXPECT_EQ(budget.reason, MTPDepthDecisionReason::BudgetLimited);
    EXPECT_EQ(controller.currentDepth(), 3);
    EXPECT_EQ(controller.stats().windows, 0u);

    auto demote = controller.recordStep(observation(/*depth=*/3, /*accepted_prefix=*/0));
    EXPECT_TRUE(demote.changed);
    EXPECT_EQ(controller.currentDepth(), 2);
}

namespace
{
    /** @brief Synthetic measured overlay; no generated production defaults change. */
    constexpr MTPDepthPolicyScope exactTP4Scope{
        MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4, 1, 15, 2048, 40, 256, 8, 90, 6};
    /** @brief Generic rows deliberately precede the measured domain to stress selection. */
    ClusterInventory scopedInventory()
    {
        ClusterInventory inventory;
        inventory.ranks.resize(1);
        inventory.ranks[0].hostname = "scope-host";
        for (int ordinal = 0; ordinal < 4; ++ordinal)
        {
            DeviceInfo gpu;
            gpu.type = DeviceType::ROCm;
            gpu.local_device_id = ordinal;
            gpu.compute_capability_major = 90;
            gpu.compute_capability_minor = 6;
            inventory.ranks[0].gpus.push_back(gpu);
        }
        return inventory;
    }
    /** @return Actual local TP membership rather than requested CLI degrees. */
    RankExecutionPlan scopedPlan()
    {
        RankExecutionPlan plan;
        plan.rank = 0;
        plan.primary_device = GlobalDeviceAddress::rocm(0);
        for (int ordinal = 0; ordinal < 4; ++ordinal)
            plan.local_tp_devices.push_back(GlobalDeviceAddress::rocm(ordinal));
        return plan;
    }
    /** @return Loaded main/predictor geometry with an explicitly excluded predictor. */
    ModelMemoryProfile scopedModel()
    {
        ModelMemoryProfile model;
        model.n_layers = 41;
        model.mtp_layer_count = 1;
        model.d_model = 2048;
        model.expert_count = 256;
        model.expert_used_count = 8;
        return model;
    }
}


TEST(Test__MTPDepthController, FrozenScopeUsesActualUniformTopologyModelAndHardware)
{
    auto plan = scopedPlan();
    auto inventory = scopedInventory();
    const auto model = scopedModel();
    auto projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
    ASSERT_TRUE(projection.scope.specified());
    auto expected = exactTP4Scope;
    expected.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket;
    EXPECT_EQ(projection.scope, expected); // Strategy is bound from the actual active execution policy separately.
    plan.local_tp_devices.clear();
    plan.local_pp_devices = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(2)};
    plan.local_pp_layer_boundaries = {0, 20, 40};
    plan.local_pp_stage_tp_info.resize(2);
    plan.local_pp_stage_tp_info[0].devices = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
    plan.local_pp_stage_tp_info[1].devices = {GlobalDeviceAddress::rocm(2), GlobalDeviceAddress::rocm(3)};
    projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
    EXPECT_EQ(projection.scope.tp_width, 2);
    EXPECT_EQ(projection.scope.pp_stages, 2);
    plan.local_pp_stage_tp_info[1].devices.pop_back();
    projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
    EXPECT_FALSE(projection.scope.specified());
    EXPECT_STREQ(projection.generic_reason, "nonuniform_tp_pp");
    plan = scopedPlan();
    plan.prev_rank = 1;
    projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
    EXPECT_FALSE(projection.scope.specified());
    EXPECT_STREQ(projection.generic_reason, "remote_pp");
    plan = scopedPlan();
    inventory.ranks[0].gpus[3].compute_capability_major = 94;
    projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
    EXPECT_FALSE(projection.scope.specified());
    EXPECT_STREQ(projection.generic_reason, "missing_or_nonuniform_hardware_architecture");
    inventory = scopedInventory();
    inventory.ranks[0].gpus[2].compute_capability_major = 0;
    EXPECT_FALSE(projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory).scope.specified());
}

TEST(Test__MTPDepthController, FrozenScopeRejectsPartialMainCoverage)
{
    const auto model = scopedModel();
    const auto inventory = scopedInventory();
    const auto complete = scopedPlan();
    auto reject = [&](const RankExecutionPlan &plan) {
        const auto projection = projectMTPDepthPolicyScopeGeometry(plan, model, 15, inventory);
        EXPECT_FALSE(projection.scope.specified());
        EXPECT_STREQ(projection.generic_reason, "incomplete_main_model_coverage");
    };
    auto partial = complete;
    partial.first_layer = 1;
    reject(partial);
    partial = complete;
    partial.last_layer = model.mainLayerCount() - 2;
    reject(partial);
    partial.last_layer = model.mainLayerCount(); // Including a predictor is not main-only whole-model work.
    reject(partial);
    partial = complete;
    partial.has_embedding = false;
    reject(partial);
    partial = complete;
    partial.has_lm_head = false;
    reject(partial);
    // An explicit full interval and the canonical all-layers sentinel agree.
    auto explicit_full = complete;
    explicit_full.last_layer = model.mainLayerCount() - 1;
    EXPECT_EQ(projectMTPDepthPolicyScopeGeometry(explicit_full, model, 15, inventory).scope,
              projectMTPDepthPolicyScopeGeometry(complete, model, 15, inventory).scope);
    auto pipeline = complete;
    pipeline.local_tp_devices.clear();
    pipeline.local_pp_devices = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
    pipeline.local_pp_layer_boundaries = {0, 20, 40};
    EXPECT_TRUE(projectMTPDepthPolicyScopeGeometry(pipeline, model, 15, inventory).scope.specified());
    for (const std::vector<int> boundaries : {std::vector<int>{}, {0, 20, 39}, {1, 20, 40},
                                            {0, 20, 20, 40}, {0, 30, 20, 40}, {0, 40, 40}})
    {
        pipeline.local_pp_layer_boundaries = boundaries;
        reject(pipeline);
    }
}


TEST(Test__MTPDepthController, DynamicMTP2WarmStartAndRegimeAHostParity)
{
    MTPDepthPolicyConfig cfg = dynamicConfig(0, 15);
    cfg.use_generated_policy = true;
    cfg.backend = MTPDepthPolicyBackend::ROCm;
    cfg.model_class = MTPDepthPolicyModelClass::MoE;
    cfg.min_depth = 1;
    cfg.max_depth = 15;
    cfg.scope = exactTP4Scope;
    cfg.scope.hidden_dim = 2560;
    cfg.scope.main_layers = 48;
    cfg.scope.expert_count = 512;
    cfg.scope.experts_per_token = 10;

    MTPDepthController ctrl(cfg, 15, MTPVerifyMode::Greedy);
    EXPECT_EQ(ctrl.currentDepth(), 7);
    EXPECT_TRUE(ctrl.mtp2Policy().valid);
    EXPECT_TRUE(ctrl.mtp2Policy().ledger.has_exact_rows);

    // Sustained zero accepts on Regime A must demote cleanly without touching legacy utility words.
    for (int i = 0; i < 4; ++i)
    {
        const auto d = ctrl.recordStep({.requested_depth = ctrl.currentDepth(),
            .effective_depth = ctrl.currentDepth(), .accepted_speculative_prefix = 0,
            .budget_limited = false, .rollback = true});
        if (i == 3)
        {
            EXPECT_TRUE(d.evaluated);
            EXPECT_LT(ctrl.currentDepth(), 7);
        }
    }
}

TEST(Test__MTPDepthController, FrozenScopeProjectsCompleteSingleStageCPUGeometry)
{
    const auto model = scopedModel(); // Qwen4-35B-A3B: d_model=2048, main_layers=40, E=256, k=8
    ClusterInventory inventory;

    // 2xCPU GlobalTP=2 full-model plan projects hidden_dim=2048 & tp_width=2 cleanly.
    RankExecutionPlan cpu_tp2;
    cpu_tp2.rank = 0;
    cpu_tp2.primary_device = GlobalDeviceAddress::cpu(0);
    cpu_tp2.global_tp_domain_size = 2;
    const auto proj2 = projectMTPDepthPolicyScopeGeometry(cpu_tp2, model, 15, inventory);
    ASSERT_TRUE(proj2.scope.specified());
    EXPECT_STREQ(proj2.generic_reason, "complete_cpu_geometry");
    EXPECT_EQ(proj2.scope.tp_width, 2);
    EXPECT_EQ(proj2.scope.pp_stages, 1);
    EXPECT_EQ(proj2.scope.hidden_dim, 2048);
    EXPECT_EQ(proj2.scope.main_layers, 40);
    EXPECT_EQ(proj2.scope.expert_count, 256);
    EXPECT_EQ(proj2.scope.experts_per_token, 8);
    EXPECT_EQ(proj2.scope.compute_capability_major, 1);
    EXPECT_EQ(proj2.scope.compute_capability_minor, 0);

    // Selecting Dynamic MTP 2.0 on this projected CPU scope resolves to Qwen4 exact-row profile 14.
    MTPDepthPolicyConfig cfg = dynamicConfig(0, 15);
    cfg.use_generated_policy = true;
    cfg.backend = MTPDepthPolicyBackend::CPU;
    cfg.model_class = MTPDepthPolicyModelClass::MoE;
    cfg.min_depth = 1;
    cfg.max_depth = 15;
    cfg.scope = proj2.scope;
    MTPDepthController ctrl(cfg, 15, MTPVerifyMode::Greedy);
    EXPECT_TRUE(ctrl.mtp2Policy().valid);
    EXPECT_TRUE(ctrl.mtp2Policy().ledger.has_exact_rows);
    EXPECT_EQ(ctrl.currentDepth(), 2);

    // Partial coverage or remote PP on CPU stays unscoped.
    auto partial = cpu_tp2;
    partial.first_layer = 1;
    EXPECT_FALSE(projectMTPDepthPolicyScopeGeometry(partial, model, 15, inventory).scope.specified());
    auto remote = cpu_tp2;
    remote.next_rank = 1;
    EXPECT_FALSE(projectMTPDepthPolicyScopeGeometry(remote, model, 15, inventory).scope.specified());
}
