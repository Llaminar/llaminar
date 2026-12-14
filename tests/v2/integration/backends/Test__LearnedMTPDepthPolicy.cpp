/**
 * @file Test__LearnedMTPDepthPolicy.cpp
 * @brief Captured CUDA/ROCm proof for legacy and confirmed survival-cost policies.
 *
 * These model-free transactions enter the public backend initializer, budget
 * publisher and fused outcome commit. The complete resident row must equal
 * its CPU arithmetic oracle, and independent expected depths distinguish actual
 * survival-cost trials from legacy learned/generic transitions. Both
 * generic keys and a synthetic complete unmeasured scope traverse captured
 * initialization/commit/replay. Synthetic geometry is not runtime provenance.
 * Installed-scope scripts compare48 outcomes and eight persistent publication
 * words/outcome. These arithmetic checks never waive an offline economic gate.
 * Utility regressions use actual canonical carry/state progress, all-depth score
 * proposals and authenticated continuation on two equal device rows. Every
 * nonhold proposal is confirmed across disjoint windows before its real trial;
 * observed emitted Y is not the verified-state comparison reward. Scoped existing
 * words39/26 hold target/count; no controller or diagnostic storage is enlarged.
 * Synthetic ROCm-domain arithmetic on CUDA is not CUDA topology admission.
 * Observe regressions separately distinguish physical draft work from eligible
 * learning windows, including maintenance clipping and carried-row boundaries.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IBackend.h"
#include "backends/IGPUGraphCapture.h"
#include "execution/mtp/MTPDeviceGenerationPolicy.h"
#include "execution/mtp/DeviceGenerationContract.h"
#include "execution/mtp/DeviceGenerationExecutionPolicy.h"
#include "execution/mtp/MTPServingForwardCaptureGeometry.h"
#include <gtest/gtest.h>
#include <array>
#include <algorithm>
#include <memory>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace sampling_math;

    /** @brief Each vendor must execute both learned sampling specializations. */
    class LearnedMTPDepthPolicy : public ::testing::TestWithParam<std::string> {};

    /** @test Learned decisions are byte-exact across captured replay/reset. */
    TEST_P(LearnedMTPDepthPolicy, CapturedCommitUsesLearnedRules)
    {
        auto *backend = GetParam() == "CUDA" ? getCUDABackend() : getROCmBackend();
        ASSERT_NE(backend, nullptr);
        const auto policy_backend = GetParam() == "CUDA"
            ? MTPDepthPolicyBackend::CUDA : MTPDepthPolicyBackend::ROCm;

        // One test-owned allocation contains immutable input and distinct
        // response/controller/publication regions. No allocation enters capture.
        constexpr int response_capacity = 32;
        constexpr int token_capacity = 4;
        constexpr int meta_offset = token_capacity;
        constexpr int base_offset = meta_offset + kSpeculativeBatchMetaCount;
        constexpr int response_offset = base_offset + 1;
        constexpr int control_offset = response_offset + response_capacity;
        constexpr int publication_offset = control_offset + kDeviceGenerationControlCount;
        constexpr int storage_count = publication_offset + 6;
        auto release = [backend](void *memory) { if (memory) backend->free(memory, 0); };
        std::unique_ptr<void, decltype(release)> allocation(
            backend->allocate(storage_count * sizeof(int), 0), release);
        ASSERT_NE(allocation, nullptr);
        auto *memory = static_cast<int *>(allocation.get());

        auto run = [&](IWorkerGPUContext &context)
        {
            context.submitAndWait([&]()
            {
                auto *stream = context.defaultStream();
                ASSERT_NE(stream, nullptr);
                for (const bool synthetic_unmeasured_scope : {false, true})
                for (const auto verify : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
                for (const int depth : {1, 2, 3})
                for (const bool full_accept : {false, true})
                {
                    SCOPED_TRACE(::testing::Message() << GetParam() << " depth=" << depth
                        << " verify=" << static_cast<int>(verify) << " accepted=" << full_accept
                        << " synthetic_unmeasured_scope=" << synthetic_unmeasured_scope);
                    MTPRuntimeConfig config;
                    config.enabled = true;
                    config.verify_mode = verify;
                    config.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
                    config.depth_policy.backend = policy_backend;
                    config.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
                    config.depth_policy.initial_depth = depth;
                    config.depth_policy.window_size = config.depth_policy.min_samples = 1;
                    config.depth_policy.cooldown_steps = 0;
                    config.depth_policy.promote_consecutive_windows = 1;
                    if (synthetic_unmeasured_scope)
                    {
                        // Deliberately non-model geometry cannot enter a future
                        // QFN measured overlay. Architecture1/0 is synthetic
                        // immutable test data, never a hardware measurement.
                        const auto device_type = policy_backend == MTPDepthPolicyBackend::CUDA
                            ? DeviceType::CUDA : DeviceType::ROCm;
                        const auto role = mtpVerifierExecutionRole(
                            declaredDeviceGenerationExecutionPolicy(device_type,
                                DeviceGenerationExecutionDomain::NativeDomain));
                        config.depth_policy.scope = {
                            .verifier_width_policy = resolveMTPVerifierPhysicalWidthPolicy(
                                role, MTPDepthPolicyMode::Dynamic),
                            .tp_width = 4, .pp_stages = 1, .retained_depth = 15,
                            .hidden_dim = 512, .main_layers = 7, .expert_count = 16,
                            .experts_per_token = 2, .compute_capability_major = 1,
                            .compute_capability_minor = 0};
                    }
                    const auto policy = resolveMTPDeviceGenerationDepthPolicy(config);
                    ASSERT_TRUE(policy.valid());

                    std::array<int, storage_count> input{};
                    std::array<int, token_capacity> target_tokens{}, acceptance{};
                    for (int token = 0; token < token_capacity; ++token)
                    {
                        target_tokens[token] = 20 + token;
                        acceptance[token] = full_accept ? 1 : 0;
                    }
                    int *meta = input.data() + meta_offset;
                    summarize_speculative_verify_batch_at_commit_boundary(10, target_tokens.data(),
                        acceptance.data(), depth, nullptr, 0, 77, 1, depth + 1,
                        input.data(), token_capacity, meta);
                    ASSERT_EQ(meta[kSpecBatchMetaOk], 1);
                    input[base_offset] = 23;
                    auto expected = input;
                    int *expected_control = expected.data() + control_offset;
                    ASSERT_TRUE(initialize_device_generation_control(response_capacity,
                        response_capacity, policy, expected_control));
                    ASSERT_EQ(prepare_device_generation_transaction_budget(depth + 1,
                        depth + 1, expected_control), depth + 1);
                    ASSERT_TRUE(commit_device_generation_and_derive_speculative_publication_metadata(
                        expected.data(), token_capacity, expected.data() + meta_offset,
                        kSpeculativeBatchMetaCount, 0, depth + 1, expected[base_offset],
                        expected.data() + response_offset, response_capacity, expected_control,
                        expected.data() + publication_offset, expected.data() + publication_offset + 1,
                        expected.data() + publication_offset + 2, expected.data() + publication_offset + 3,
                        expected.data() + publication_offset + 4));
                    EXPECT_EQ(expected_control[kDeviceGenerationControlLearnedDepthMatchedWindows], 0);
                    EXPECT_EQ(expected_control[kDeviceGenerationControlDepthEvaluatedWindows], 1);
                    if (full_accept)
                    {
                        // Dynamic MTP 2.0 Regime A promotes or holds at full acceptance
                        // while preserving capacity through fifteen.
                        EXPECT_GE(expected_control[kDeviceGenerationControlCurrentDraftDepth], depth);
                        EXPECT_LE(expected_control[kDeviceGenerationControlCurrentDraftDepth], 15);
                    }
                    else if (policy_backend == MTPDepthPolicyBackend::ROCm &&
                             verify == MTPVerifyMode::SpeculativeSampling && depth == 3)
                    {
                        // Zero acceptance demotes cleanly from depth 3.
                        EXPECT_LT(expected_control[kDeviceGenerationControlCurrentDraftDepth], 3);
                    }

                    ASSERT_TRUE(backend->hostToDevice(memory, input.data(), sizeof(input), 0, stream));
                    auto capture = context.createGraphCapture(stream);
                    ASSERT_NE(capture, nullptr);
                    ASSERT_TRUE(capture->beginCapture());
                    ASSERT_TRUE(backend->enqueueInitializeDeviceGeneration(1, response_capacity, policy,
                        DeviceGenerationLeadingRowDisposition::PendingResponse, response_capacity,
                        memory + response_offset, kDeviceGenerationControlCount, memory + control_offset, 0, stream));
                    ASSERT_TRUE(backend->enqueuePrepareDeviceGenerationTransactionBudget(memory + control_offset,
                        kDeviceGenerationControlCount, 1, depth + 1, nullptr, nullptr, nullptr, 0, stream));
                    ASSERT_TRUE(backend->enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata(
                        memory, token_capacity, memory + meta_offset, kSpeculativeBatchMetaCount,
                        memory + base_offset, 1, depth + 1, memory + response_offset, response_capacity,
                        memory + control_offset, kDeviceGenerationControlCount, 0, stream,
                        memory + publication_offset, memory + publication_offset + 1,
                        memory + publication_offset + 2, memory + publication_offset + 3,
                        memory + publication_offset + 4, nullptr, nullptr, nullptr, nullptr,
                        memory + publication_offset + 5));
                    ASSERT_TRUE(capture->endCapture());
                    ASSERT_TRUE(capture->instantiate());
                    for (int replay = 0; replay < 3; ++replay)
                    {
                        ASSERT_TRUE(capture->launch());
                        // Terminal test observation only; there is no transfer
                        // or host decision inside the captured transaction.
                        std::array<int, storage_count> actual{};
                        ASSERT_TRUE(backend->deviceToHost(actual.data(), memory, sizeof(actual), 0, stream));
                        ASSERT_TRUE(backend->synchronizeStream(stream, 0));
                        for (int index = 0; index < kDeviceGenerationControlCount; ++index)
                            EXPECT_EQ(actual[control_offset + index], expected[control_offset + index]) << index;
                        EXPECT_TRUE(device_generation_policy_matches(actual.data() + control_offset, policy));
                        EXPECT_EQ(actual[control_offset + kDeviceGenerationControlLearnedScopeHiddenDim],
                                  synthetic_unmeasured_scope ? 512 : 0);
                        EXPECT_EQ(actual[control_offset + kDeviceGenerationControlLearnedScopeComputeCapabilityMajor],
                                  synthetic_unmeasured_scope ? 1 : 0);
                        EXPECT_EQ(actual[publication_offset + 3], 1);
                    }
                }
            });
        };
        if (GetParam() == "CUDA") run(GPUDeviceContextPool::instance().getNvidiaContext(0));
        else run(GPUDeviceContextPool::instance().getAMDContext(0));
    }

    /**
     * @test Observe retains eligible windows while pricing all physical drafts.
     *
     * Six public transactions include full/zero/partial acceptance and both
     * uncarried and carried maintenance clipping. A 1024-sample window cannot
     * evaluate or reset during this sequence. The CPU complete-row oracle is
     * supplemented by independent integer counts so shared arithmetic cannot
     * silently substitute consumed comparisons for physical or eligible work.
     */
    TEST_P(LearnedMTPDepthPolicy, ObserveEligibleWindowExcludesClippedPhysicalWork)
    {
        auto *backend = GetParam() == "CUDA" ? getCUDABackend() : getROCmBackend();
        ASSERT_NE(backend, nullptr);
        constexpr int steps = 6;
        constexpr int token_stride = 16;
        constexpr int meta_in_step = token_stride;
        constexpr int base_in_step = meta_in_step + kSpeculativeBatchMetaCount;
        constexpr int maintenance_in_step = base_in_step + 1;
        constexpr int maintenance_due_in_step = maintenance_in_step + 1;
        constexpr int boundary_advanced_in_step = maintenance_due_in_step + 1;
        constexpr int step_stride = boundary_advanced_in_step + 1;
        constexpr int response_capacity = 128;
        constexpr int response_offset = steps * step_stride;
        constexpr int control_offset = response_offset + response_capacity;
        constexpr int publication_offset = control_offset + kDeviceGenerationControlCount;
        constexpr int storage_count = publication_offset + 6;
        auto release = [backend](void *memory) { if (memory) backend->free(memory, 0); };
        std::unique_ptr<void, decltype(release)> allocation(
            backend->allocate(storage_count * sizeof(int), 0), release);
        ASSERT_NE(allocation, nullptr);
        auto *memory = static_cast<int *>(allocation.get());

        auto run = [&](IWorkerGPUContext &context)
        {
            context.submitAndWait([&]()
            {
                auto *stream = context.defaultStream();
                ASSERT_NE(stream, nullptr);
                for (const auto verify : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
                for (const int depth : {1, 5, 15})
                {
                    SCOPED_TRACE(::testing::Message() << GetParam() << " depth=" << depth
                        << " verify=" << static_cast<int>(verify));
                    MTPRuntimeConfig config;
                    config.enabled = true;
                    config.verify_mode = verify;
                    config.draft_tokens = depth;
                    config.depth_policy.mode = MTPDepthPolicyMode::Observe;
                    config.depth_policy.backend = GetParam() == "CUDA"
                        ? MTPDepthPolicyBackend::CUDA : MTPDepthPolicyBackend::ROCm;
                    config.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
                    config.depth_policy.initial_depth = depth;
                    config.depth_policy.window_size = config.depth_policy.min_samples = 1024;
                    const auto policy = resolveMTPDeviceGenerationDepthPolicy(config);
                    ASSERT_TRUE(policy.valid());
                    ASSERT_EQ(policy.mode, DeviceGenerationPolicyMode::Observe);
                    ASSERT_FALSE(policy.learned.enabled);
                    ASSERT_EQ(policy.initial_depth, depth);

                    std::array<int, storage_count> input{};
                    // Poison mutable bytes before first admission and every
                    // retained replay; immutable transaction inputs stay fixed.
                    std::fill(input.begin() + response_offset, input.end(), 0x35353535);
                    auto expected = input;
                    auto *control = expected.data() + control_offset;
                    ASSERT_TRUE(initialize_device_generation_control(response_capacity,
                        response_capacity, policy, control));
                    constexpr std::array<int, steps> leading_rows{0, 0, 1, 1, 0, 0};
                    int first_token = 10;
                    int base = 23;
                    int eligible_runs = 0;
                    int eligible_accepted = 0;
                    for (int step = 0; step < steps; ++step)
                    {
                        SCOPED_TRACE(::testing::Message() << "transaction=" << step);
                        const bool clipped = step == 2 || step == 4;
                        const int maintenance = clipped ? 1 : depth + 1;
                        const int offset = step * step_stride;
                        auto *tokens = input.data() + offset;
                        auto *meta = tokens + meta_in_step;
                        std::array<int, token_stride> row_tokens{};
                        std::array<int, token_stride> accepted{};
                        accepted.fill(1);
                        for (int row = 0; row < token_stride; ++row)
                            row_tokens[row] = 100 + step * token_stride + row;
                        if (step == 1 || (step == 5 && depth == 1)) accepted[0] = 0;
                        if (step == 5 && depth > 1) accepted[1] = 0;
                        EXPECT_EQ(control[kDeviceGenerationControlNextLeadingCommittedOutputCount], leading_rows[step]);
                        summarize_speculative_verify_batch_at_commit_boundary(first_token,
                            row_tokens.data(), accepted.data(), depth, nullptr, 0,
                            1000 + step, 1, maintenance, tokens, token_stride, meta,
                            nullptr, leading_rows[step]);
                        ASSERT_EQ(meta[kSpecBatchMetaOk], 1);
                        input[offset + base_in_step] = base;
                        input[offset + maintenance_in_step] = maintenance;
                        std::copy_n(input.data() + offset, step_stride, expected.data() + offset);
                        ASSERT_EQ(prepare_device_generation_transaction_budget(depth + 1,
                            maintenance, control), maintenance);
                        const int previous_eligible_accepted = eligible_accepted;
                        if (!clipped)
                        {
                            ++eligible_runs;
                            eligible_accepted += step == 0 || step == 3 ? depth
                                : step == 5 && depth > 1 ? 1 : 0;
                        }
                        ASSERT_TRUE(commit_device_generation_and_derive_speculative_publication_metadata(
                            expected.data() + offset, token_stride, expected.data() + offset + meta_in_step,
                            kSpeculativeBatchMetaCount, 0, depth + 1, base,
                            expected.data() + response_offset, response_capacity, control,
                            expected.data() + publication_offset, expected.data() + publication_offset + 1,
                            expected.data() + publication_offset + 2, expected.data() + publication_offset + 3,
                            expected.data() + publication_offset + 4));
                        EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], depth);
                        EXPECT_EQ(control[kDeviceGenerationControlDepthWindowVerifierRuns], eligible_runs);
                        EXPECT_EQ(control[kDeviceGenerationControlDepthWindowAttemptedTokens], eligible_runs * depth);
                        EXPECT_EQ(control[kDeviceGenerationControlDepthWindowAcceptedTokens], eligible_accepted);
                        EXPECT_EQ(control[kDeviceGenerationControlAttemptedDraftTokenCount], (step + 1) * depth);
                        if (clipped)
                        {
                            EXPECT_EQ(eligible_accepted, previous_eligible_accepted);
                            // At depth1 a carried clipped transaction compares
                            // its sole draft and reports full acceptance, yet
                            // remains ineligible because its commit budget is1.
                            EXPECT_EQ(meta[kSpecBatchMetaAcceptedSpeculativePrefix], step == 2 ? 1 : 0);
                            EXPECT_EQ(meta[kSpecBatchMetaConsumedVerifierRows], step == 2 ? 1 : 0);
                            EXPECT_EQ(meta[kSpecBatchMetaCommitBoundaryClipped], step == 4 || depth > 1 ? 1 : 0);
                        }
                        first_token = expected[publication_offset + 4];
                        base = expected[publication_offset + 1];
                    }
                    const int partial = depth > 1 ? 1 : 0;
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowVerifierRuns], 4);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowAttemptedTokens], 4 * depth);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowAcceptedTokens], 2 * depth + partial);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowRejectedTokens], 2 * depth - partial);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowFullAccepts], 2);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowZeroAccepts], depth == 1 ? 2 : 1);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowRollbacks], 2);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthWindowAcceptedPrefixSum], 2 * depth + partial);
                    EXPECT_EQ(control[kDeviceGenerationControlAttemptedDraftTokenCount], 6 * depth);
                    EXPECT_EQ(control[kDeviceGenerationControlAcceptedSpeculativeTokenCount], 2 * depth + partial + 1);
                    EXPECT_EQ(control[kDeviceGenerationControlConsumedVerifierRowCount], 2 * depth + 2 + (depth == 1 ? 1 : 2));
                    EXPECT_EQ(control[kDeviceGenerationControlDepthEvaluatedWindows], 0);
                    EXPECT_EQ(control[kDeviceGenerationControlDepthUpdates], 0);
                    EXPECT_EQ(control[kDeviceGenerationControlLearnedDepthMatchedWindows], 0);
                    EXPECT_EQ(control[kDeviceGenerationControlTransactionCount], steps);
                    EXPECT_EQ(control[kDeviceGenerationControlOk], 1);
                    EXPECT_EQ(control[kDeviceGenerationControlRequestComplete], 0);

                    ASSERT_TRUE(backend->hostToDevice(memory, input.data(), sizeof(input), 0, stream));
                    auto capture = context.createGraphCapture(stream);
                    ASSERT_NE(capture, nullptr);
                    ASSERT_TRUE(capture->beginCapture());
                    ASSERT_TRUE(backend->enqueueInitializeDeviceGeneration(1, response_capacity, policy,
                        DeviceGenerationLeadingRowDisposition::PendingResponse, response_capacity,
                        memory + response_offset, kDeviceGenerationControlCount, memory + control_offset, 0, stream));
                    for (int step = 0; step < steps; ++step)
                    {
                        const int offset = step * step_stride;
                        ASSERT_TRUE(backend->enqueuePrepareDeviceGenerationTransactionBudget(memory + control_offset,
                            kDeviceGenerationControlCount, 1, depth + 1,
                            memory + offset + maintenance_in_step, memory + offset + maintenance_due_in_step,
                            memory + offset + boundary_advanced_in_step, 0, stream));
                        ASSERT_TRUE(backend->enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata(
                            memory + offset, token_stride, memory + offset + meta_in_step, kSpeculativeBatchMetaCount,
                            memory + offset + base_in_step, 1, depth + 1, memory + response_offset, response_capacity,
                            memory + control_offset, kDeviceGenerationControlCount, 0, stream,
                            memory + publication_offset, memory + publication_offset + 1,
                            memory + publication_offset + 2, memory + publication_offset + 3,
                            memory + publication_offset + 4, nullptr, nullptr, nullptr, nullptr,
                            memory + publication_offset + 5));
                    }
                    ASSERT_TRUE(capture->endCapture());
                    ASSERT_TRUE(capture->instantiate());
                    for (int replay = 0; replay < 20; ++replay)
                    {
                        SCOPED_TRACE(::testing::Message() << "retained_replay=" << replay);
                        // Test-only terminal observation and explicit setup
                        // writes occur outside capture, never inside a branch.
                        ASSERT_TRUE(backend->hostToDevice(memory, input.data(), sizeof(input), 0, stream));
                        ASSERT_TRUE(capture->launch());
                        std::array<int, storage_count> actual{};
                        ASSERT_TRUE(backend->deviceToHost(actual.data(), memory, sizeof(actual), 0, stream));
                        ASSERT_TRUE(backend->synchronizeStream(stream, 0));
                        for (int index = 0; index < kDeviceGenerationControlCount; ++index)
                            EXPECT_EQ(actual[control_offset + index], expected[control_offset + index]) << index;
                        EXPECT_TRUE(device_generation_policy_matches(actual.data() + control_offset, policy));
                        for (int index = 0; index < control[kDeviceGenerationControlResponseTokenCount]; ++index)
                            EXPECT_EQ(actual[response_offset + index], expected[response_offset + index]) << index;
                        EXPECT_EQ(actual[publication_offset + 3], 1);
                    }
                }
            });
        };
        if (GetParam() == "CUDA") run(GPUDeviceContextPool::instance().getNvidiaContext(0));
        else run(GPUDeviceContextPool::instance().getAMDContext(0));
    }

    /**
     * @test Installed scoped controller words match CPU arithmetic at every depth.
     *
     * Immutable compact outcomes are scripted before capture; this is a model-
     * free controller arithmetic proof, not loaded-model or runtime scope
     * provenance. The public initializer, budget publisher and atomic outcome
     * commit execute on device. Per-step copies remain D2D until one terminal
     * test observation. No replacement learned table or test-only kernel exists.
     */
    TEST_P(LearnedMTPDepthPolicy, InstalledScopedAllDepthsPreserveCompleteControlOnReplay)
    {
        auto *backend = GetParam() == "CUDA" ? getCUDABackend() : getROCmBackend();
        ASSERT_NE(backend, nullptr);
        const auto policy_backend = GetParam() == "CUDA"
            ? MTPDepthPolicyBackend::CUDA : MTPDepthPolicyBackend::ROCm;
        enum class AcceptanceProfile { Zero, Partial, Full, StationaryTwo, StationaryThree, ScopedNoFull };
        constexpr int maximum_depth = 15;
        constexpr int token_capacity = maximum_depth + 1;
        constexpr int outcomes = 48;
        constexpr int response_capacity = 1024;
        constexpr int token_offset = 0;
        constexpr int meta_offset = token_offset + outcomes * token_capacity;
        constexpr int base_offset = meta_offset + outcomes * kSpeculativeBatchMetaCount;
        constexpr int response_offset = base_offset + outcomes;
        constexpr int control_offset = response_offset + response_capacity;
        constexpr int publication_offset = control_offset + kDeviceGenerationControlCount;
        constexpr int common_publication_words = 7;
        // Seven outputs share the CPU arithmetic oracle; the backend also owns
        // a distinct verifier-condition mailbox for each persistent outcome.
        constexpr int publication_words = common_publication_words + 1;
        constexpr int snapshot_offset = publication_offset + outcomes * publication_words;
        constexpr int journal_offset = snapshot_offset + (outcomes + 1) * kDeviceGenerationControlCount;
        constexpr int journal_words = sizeof(MTPDiagnosticRecordStorage) / sizeof(int);
        constexpr int storage_count = journal_offset + journal_words;
        static_assert(sizeof(MTPDiagnosticRecordStorage) == 3912);
        static_assert(kDeviceGenerationControlCount == 132);
        static_assert(journal_offset % 2 == 0); // Preserve the bank's native eight-byte alignment.
        static_assert(outcomes * token_capacity < response_capacity);
        static_assert(maximum_depth <= DeviceGenerationPolicy::kMaximumSupportedDraftDepth);
        auto release = [backend](void *memory) { if (memory) backend->free(memory, 0); };
        std::unique_ptr<void, decltype(release)> allocation(
            backend->allocate(storage_count * sizeof(int), 0), release);
        ASSERT_NE(allocation, nullptr);
        auto *memory = static_cast<int *>(allocation.get());

        // Backend-local scalar fixtures cover the actual installed ROCm scope.
        // CUDA exercises the same complete geometry with its declared native
        // width strategy and synthetic architecture1/0; it remains unmeasured.
        auto run = [&](IWorkerGPUContext &context)
        {
            context.submitAndWait([&]()
            {
                auto *stream = context.defaultStream();
                ASSERT_NE(stream, nullptr);
                for (const bool complete_scope : {false, true})
                for (const auto verify : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
                for (int initial_depth = 0; initial_depth <= maximum_depth; ++initial_depth)
                for (const auto profile : {AcceptanceProfile::Zero, AcceptanceProfile::Partial, AcceptanceProfile::Full,
                                           AcceptanceProfile::StationaryTwo, AcceptanceProfile::StationaryThree, AcceptanceProfile::ScopedNoFull})
                {
                    if ((profile == AcceptanceProfile::StationaryTwo || profile == AcceptanceProfile::StationaryThree) &&
                        initial_depth != 5) continue; // Focus the two reproduced cycles without multiplying the full sweep.
                    const bool scoped_no_full = profile == AcceptanceProfile::ScopedNoFull;
                    if (scoped_no_full && (!complete_scope || verify != MTPVerifyMode::Greedy || initial_depth != 3))
                        continue;
                    // Both native compilers execute the REAL installed ROCm
                    // policy as immutable arithmetic input. On CUDA this is not
                    // a claim of ROCm hardware/model/topology admission.
                    const auto learned_backend = scoped_no_full ? MTPDepthPolicyBackend::ROCm : policy_backend;
                    SCOPED_TRACE(::testing::Message() << GetParam() << " initial=" << initial_depth
                        << " verify=" << static_cast<int>(verify) << " profile=" << static_cast<int>(profile)
                        << " complete_scope=" << complete_scope);
                    MTPRuntimeConfig config;
                    config.enabled = true;
                    config.draft_tokens = maximum_depth;
                    config.graph_capacity_draft_tokens = maximum_depth;
                    config.verify_mode = verify;
                    config.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
                    config.depth_policy.backend = learned_backend;
                    config.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
                    config.depth_policy.min_depth = 1;
                    config.depth_policy.max_depth = maximum_depth;
                    config.depth_policy.initial_depth = initial_depth;
                    if (complete_scope)
                    {
                        const auto device_type = policy_backend == MTPDepthPolicyBackend::CUDA
                            ? DeviceType::CUDA : DeviceType::ROCm;
                        const auto role = mtpVerifierExecutionRole(
                            declaredDeviceGenerationExecutionPolicy(device_type,
                                DeviceGenerationExecutionDomain::NativeDomain));
                        config.depth_policy.scope = {
                            .verifier_width_policy = scoped_no_full ? MTPVerifierPhysicalWidthPolicy::ExactLogicalRows
                                : resolveMTPVerifierPhysicalWidthPolicy(role, MTPDepthPolicyMode::Dynamic),
                            .tp_width = 4, .pp_stages = 1, .retained_depth = maximum_depth,
                            .hidden_dim = 2560, .main_layers = 48, .expert_count = 512,
                            .experts_per_token = 10,
                            .compute_capability_major = learned_backend == MTPDepthPolicyBackend::ROCm ? 90 : 1,
                            .compute_capability_minor = learned_backend == MTPDepthPolicyBackend::ROCm ? 6 : 0};
                    }
                    const auto policy = resolveMTPDeviceGenerationDepthPolicy(config);
                    ASSERT_TRUE(policy.valid());
                    // Keep production defaults: partial windows, cooldown and
                    // hold timing are part of the equality, not bypassed here.
                    ASSERT_EQ(policy.window_size, 16);
                    ASSERT_EQ(policy.minimum_samples, 4);
                    ASSERT_EQ(policy.cooldown_steps, 8);
                    ASSERT_EQ(policy.promote_consecutive_windows, 3);
                    const bool measured = complete_scope && learned_backend == MTPDepthPolicyBackend::ROCm;
                    ASSERT_EQ(policy.learned.scope.specified(), complete_scope)
                        << "Install the complete trained ROCm domain before this native gate";
                    if (measured && initial_depth == 0)
                    {
                        const auto entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
                            policy.learned.backend, policy.learned.model_class,
                            policy.learned.verify_mode, policy.learned.scope);
                        ASSERT_TRUE(entry.valid);
                        EXPECT_EQ(policy.initial_depth, entry.initial_depth);
                    }

                    std::array<int, storage_count> input{};
                    auto expected = input;
                    // One preallocated bank is optional evidence, never controller state.
                    // Generic scripts prove null-disabled no-write behavior; scoped
                    // scripts cover holds/moves and censored/full/zero evidence.
                    const bool journal_enabled = complete_scope &&
                        (profile == AcceptanceProfile::Zero || profile == AcceptanceProfile::StationaryTwo ||
                         profile == AcceptanceProfile::StationaryThree);
                    const int generation_budget = journal_enabled ? 256 : response_capacity;
                    if (journal_enabled)
                        ASSERT_TRUE(validMTPDepthTransactionTraceAdmission(DeviceGenerationAdmissionKind::NewRequest,
                            1, generation_budget));
                    MTPDiagnosticRecordStorage expected_storage{};
                    MTPDepthTransactionTrace &expected_trace = expected_storage.trace_with_mtp2.depth_transaction_trace;
                    MTP2CalibrationTail &expected_mtp2_cal = expected_storage.trace_with_mtp2.mtp2_calibration;
                    int *control = expected.data() + control_offset;
                    ASSERT_TRUE(initialize_device_generation_control(generation_budget,
                        response_capacity, policy, control));
                    std::copy_n(control, kDeviceGenerationControlCount,
                        expected.data() + snapshot_offset);
                    std::array<int, outcomes> verifier_rows{};
                    int condition_token = 1000;
                    for (int step = 0; step < outcomes; ++step)
                    {
                        const int depth = control[kDeviceGenerationControlCurrentDraftDepth];
                        const int leading = control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
                        const int accepted = profile == AcceptanceProfile::Full ? depth
                            : profile == AcceptanceProfile::Zero ? 0
                            : scoped_no_full ? depth - 1
                            : profile == AcceptanceProfile::StationaryTwo ? std::min(depth, 2)
                            : profile == AcceptanceProfile::StationaryThree ? std::min(depth, 3)
                            : depth == 1 ? step % 2 : depth / 2;
                        const bool full = accepted == depth;
                        verifier_rows[step] = depth + 1;
                        int *tokens = input.data() + token_offset + step * token_capacity;
                        std::array<int, token_capacity> target_tokens{}, acceptance{};
                        for (int token = 0; token < token_capacity; ++token)
                        {
                            target_tokens[token] = 1000 + step * token_capacity + token;
                            acceptance[token] = token < accepted ? 1 : 0;
                        }
                        int *meta = input.data() + meta_offset + step * kSpeculativeBatchMetaCount;
                        // Canonical publication is essential: a full batch commits
                        // d+1 states; a rejected batch carries its correction token.
                        summarize_speculative_verify_batch_at_commit_boundary(condition_token,
                            target_tokens.data(), acceptance.data(), depth, nullptr, 0,
                            20000 + step, 1, depth + 1, tokens, token_capacity, meta, nullptr, leading);
                        ASSERT_EQ(meta[kSpecBatchMetaOk], 1);
                        input[base_offset + step] = 23 + step * token_capacity;
                        std::copy_n(tokens, token_capacity,
                            expected.data() + token_offset + step * token_capacity);
                        std::copy_n(meta, kSpeculativeBatchMetaCount,
                            expected.data() + meta_offset + step * kSpeculativeBatchMetaCount);
                        expected[base_offset + step] = input[base_offset + step];
                        ASSERT_EQ(prepare_device_generation_transaction_budget(
                            verifier_rows[step], verifier_rows[step], control), verifier_rows[step]);
                        const int previous_full = control[kDeviceGenerationControlDepthWindowFullAccepts];
                        const int previous_promotions = control[kDeviceGenerationControlDepthPromotions];
                        std::array<int, kDeviceGenerationControlCount> before_window{};
                        std::copy_n(control, kDeviceGenerationControlCount, before_window.data());
                        int *publication = expected.data() + publication_offset + step * publication_words;
                        ASSERT_TRUE(commit_device_generation_and_derive_speculative_publication_metadata(
                            expected.data() + token_offset + step * token_capacity, token_capacity,
                            expected.data() + meta_offset + step * kSpeculativeBatchMetaCount,
                            kSpeculativeBatchMetaCount, 0, verifier_rows[step], expected[base_offset + step],
                            expected.data() + response_offset, response_capacity, control,
                            publication, publication + 1, publication + 2, publication + 3,
                            publication + 4, publication + 5, publication + 6,
                            journal_enabled ? &expected_trace : nullptr,
                            journal_enabled ? &expected_mtp2_cal : nullptr));
                        if (journal_enabled)
                        {
                            MTPDepthTransactionTraceValues entry;
                            ASSERT_TRUE(unpackMTPDepthTransactionTraceRecord(expected_trace.records[step], &entry));
                            EXPECT_EQ(entry.pre_depth, depth); EXPECT_EQ(entry.accepted_prefix, accepted);
                            EXPECT_EQ(entry.post_depth, control[kDeviceGenerationControlCurrentDraftDepth]);
                            EXPECT_EQ(entry.recommended_depth, control[kDeviceGenerationControlDepthLastRecommendedDepth]);
                            EXPECT_EQ(entry.rollback, !full); EXPECT_FALSE(entry.host_observation);
                            EXPECT_FALSE(entry.budget_limited);
                            EXPECT_EQ(entry.incoming_debt, leading != 0);
                            EXPECT_EQ(entry.outgoing_debt,
                                control[kDeviceGenerationControlNextLeadingCommittedOutputCount] != 0);
                            EXPECT_FALSE(entry.model_stopped);
                            EXPECT_EQ(entry.token_witness, control[kDeviceGenerationControlResponseTokenCount]);
                            EXPECT_EQ(entry.evaluated_windows, control[kDeviceGenerationControlDepthEvaluatedWindows]);
                            if (step == 0)
                                for (int word = 0; word < kDeviceGenerationControlCount; ++word)
                                    EXPECT_EQ(expected_trace.initial_control[word], before_window[word]) << word;
                        }
                        condition_token = publication[4];
                        const int published = control[kDeviceGenerationControlPublishedStateCommitCount] -
                            before_window[kDeviceGenerationControlPublishedStateCommitCount];
                        EXPECT_EQ(published, accepted + 1);
                        EXPECT_EQ(control[kDeviceGenerationControlLastTransactionEmittedTokenCount] + leading -
                            control[kDeviceGenerationControlNextLeadingCommittedOutputCount], published);
                        if (measured)
                        {
                            EXPECT_EQ(control[kDeviceGenerationControlLearnedDepthMatchedWindows], 0);
                            // Dynamic MTP 2.0 Regime A evaluates the 32B prefix histogram
                            // at the first eval_cadence boundary (step == 3, 4 samples)
                            // over the installed ROCm hardware cost ledger.
                            if (step == 3 && policy.initial_depth == 5)
                            {
                                EXPECT_EQ(control[kDeviceGenerationControlDepthEvaluatedWindows], 1);
                                if (profile == AcceptanceProfile::Zero)
                                {
                                    EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], 1);
                                    EXPECT_EQ(control[kDeviceGenerationControlDepthLastRecommendedDepth], 1);
                                }
                                else if (profile == AcceptanceProfile::Full)
                                {
                                    EXPECT_GT(control[kDeviceGenerationControlCurrentDraftDepth], 5);
                                    EXPECT_GT(control[kDeviceGenerationControlDepthLastRecommendedDepth], 5);
                                }
                                else if (profile == AcceptanceProfile::StationaryTwo)
                                {
                                    EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], 2);
                                    EXPECT_EQ(control[kDeviceGenerationControlDepthLastRecommendedDepth], 2);
                                }
                                else if (profile == AcceptanceProfile::StationaryThree)
                                {
                                    EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], 7);
                                    EXPECT_EQ(control[kDeviceGenerationControlDepthLastRecommendedDepth], 7);
                                }
                            }
                            if (scoped_no_full && step == 3)
                            {
                                EXPECT_EQ(control[kDeviceGenerationControlDepthEvaluatedWindows], 1);
                                EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], 2);
                                EXPECT_EQ(control[kDeviceGenerationControlDepthLastRecommendedDepth], 2);
                            }
                        }
                        std::copy_n(control, kDeviceGenerationControlCount,
                            expected.data() + snapshot_offset + (step + 1) * kDeviceGenerationControlCount);
                    }
                    ASSERT_EQ(control[kDeviceGenerationControlTransactionCount], outcomes);
                    ASSERT_EQ(control[kDeviceGenerationControlRequestComplete], 0);
                    if (measured) EXPECT_EQ(control[kDeviceGenerationControlLearnedDepthMatchedWindows], 0);

                    ASSERT_TRUE(backend->hostToDevice(memory, input.data(), sizeof(input), 0, stream));
                    auto capture = context.createGraphCapture(stream);
                    ASSERT_NE(capture, nullptr);
                    ASSERT_TRUE(capture->beginCapture());
                    ASSERT_TRUE(backend->enqueueInitializeDeviceGeneration(1, generation_budget, policy,
                        DeviceGenerationLeadingRowDisposition::PendingResponse, response_capacity,
                        memory + response_offset, kDeviceGenerationControlCount, memory + control_offset, 0, stream));
                    // Capture the copy on the exact stream. The blocking raw
                    // compatibility copy publishes an external event and is
                    // intentionally unavailable inside a retained graph.
                    ASSERT_TRUE(backend->deviceCopyAsync(memory + snapshot_offset, memory + control_offset,
                        kDeviceGenerationControlCount * sizeof(int), 0, stream));
                    for (int step = 0; step < outcomes; ++step)
                    {
                        ASSERT_TRUE(backend->enqueuePrepareDeviceGenerationTransactionBudget(memory + control_offset,
                            kDeviceGenerationControlCount, 1, verifier_rows[step], nullptr, nullptr, nullptr, 0, stream));
                        int *publication = memory + publication_offset + step * publication_words;
                        ASSERT_TRUE(backend->enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata(
                            memory + token_offset + step * token_capacity, token_capacity,
                            memory + meta_offset + step * kSpeculativeBatchMetaCount, kSpeculativeBatchMetaCount,
                            memory + base_offset + step, 1, verifier_rows[step], memory + response_offset,
                            response_capacity, memory + control_offset, kDeviceGenerationControlCount, 0, stream,
                            publication, publication + 1, publication + 2, publication + 3,
                            publication + 4, publication + 5, publication + 6,
                            /*out_next_sidecar_condition_tokens_device=*/nullptr,
                            /*out_next_sidecar_position_ids_device=*/nullptr,
                            /*out_next_verifier_condition_tokens_device=*/publication + common_publication_words,
                            /*verifier_input_tokens_device=*/nullptr, /*verifier_input_token_stride=*/0,
                            /*out_committed_verifier_identity_device=*/nullptr,
                            journal_enabled ? reinterpret_cast<MTPDepthTransactionTrace *>(memory + journal_offset) : nullptr));
                        ASSERT_TRUE(backend->deviceCopyAsync(
                            memory + snapshot_offset + (step + 1) * kDeviceGenerationControlCount,
                            memory + control_offset, kDeviceGenerationControlCount * sizeof(int), 0, stream));
                    }
                    ASSERT_TRUE(capture->endCapture());
                    ASSERT_TRUE(capture->instantiate());
                    for (int replay = 0; replay < 3; ++replay)
                    {
                        // Dirty every mutable row, restore only immutable
                        // script inputs, and reuse this exact native executable.
                        auto dirty = input;
                        const int poison = -7000 - replay;
                        std::fill(dirty.begin() + response_offset, dirty.end(), poison);
                        ASSERT_TRUE(backend->hostToDevice(memory, dirty.data(), sizeof(dirty), 0, stream));
                        ASSERT_TRUE(capture->launch());
                        std::array<int, storage_count> actual{};
                        ASSERT_TRUE(backend->deviceToHost(actual.data(), memory, sizeof(actual), 0, stream));
                        for (int step = 0; step <= outcomes; ++step)
                        {
                            const int offset = snapshot_offset + step * kDeviceGenerationControlCount;
                            EXPECT_TRUE(device_generation_policy_matches(actual.data() + offset, policy));
                            for (int word = 0; word < kDeviceGenerationControlCount; ++word)
                                EXPECT_EQ(actual[offset + word], expected[offset + word])
                                    << "replay=" << replay << " step=" << step << " word=" << word;
                        }
                        for (int word = 0; word < kDeviceGenerationControlCount; ++word)
                            EXPECT_EQ(actual[control_offset + word], expected[control_offset + word]) << word;
                        for (int step = 0; step < outcomes; ++step)
                        {
                            const int offset = publication_offset + step * publication_words;
                            for (int word = 0; word < common_publication_words; ++word)
                                EXPECT_EQ(actual[offset + word], expected[offset + word])
                                    << "step=" << step << " word=" << word;
                            // CUDA and ROCm publish the committed next condition
                            // into this separate verifier mailbox after the common
                            // transaction. Keep this check distinct from CPU math.
                            EXPECT_EQ(actual[offset + common_publication_words], expected[offset + 4])
                                << "verifier condition step=" << step;
                        }
                        const int entries = journal_enabled
                            ? actual[control_offset + kDeviceGenerationControlTransactionCount] : 0;
                        const std::size_t populated_bytes = mtpDepthTransactionTraceBytes(entries);
                        constexpr int cal_word_offset = static_cast<int>(
                            offsetof(MTPDepthTransactionTraceWithMTP2, mtp2_calibration) / sizeof(int));
                        if (journal_enabled) EXPECT_EQ(entries, outcomes);
                        if (populated_bytes != 0)
                            EXPECT_EQ(std::memcmp(actual.data() + journal_offset,
                                &expected_trace, populated_bytes), 0) << "replay=" << replay;
                        // Lazy reset overwrites only populated records and (when enabled)
                        // the trailing 296-byte MTP2CalibrationTail. The unpopulated gap
                        // remains poisoned and must never become copied evidence.
                        const int poison_end_word = journal_enabled ? cal_word_offset : journal_words;
                        for (int word = static_cast<int>(populated_bytes / sizeof(int)); word < poison_end_word; ++word)
                            EXPECT_EQ(actual[journal_offset + word], poison)
                                << "replay=" << replay << " journal tail word=" << word;
                        if (journal_enabled)
                            EXPECT_EQ(std::memcmp(actual.data() + journal_offset + cal_word_offset,
                                &expected_mtp2_cal, sizeof(MTP2CalibrationTail)), 0)
                                << "replay=" << replay << " mtp2_calibration";
                        const int emitted = control[kDeviceGenerationControlResponseTokenCount];
                        for (int token = 0; token < response_capacity; ++token)
                            EXPECT_EQ(actual[response_offset + token], token < emitted ? expected[response_offset + token] : poison) << token;
                    }
                }
            });
        };
        if (GetParam() == "CUDA") run(GPUDeviceContextPool::instance().getNvidiaContext(0));
        else run(GPUDeviceContextPool::instance().getAMDContext(0));
    }

    /** @brief Native script choices, with no alternative controller implementation. */
    INSTANTIATE_TEST_SUITE_P(Backends, LearnedMTPDepthPolicy, ::testing::Values("CUDA", "ROCm"),
        [](const ::testing::TestParamInfo<std::string> &info) { return info.param; });
}
